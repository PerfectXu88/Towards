import datetime
import json
import os
import sys
import tempfile
import warnings
from collections import defaultdict
from io import TextIOBase
from typing import Any, Dict, List, Mapping, Optional, Sequence, TextIO, Tuple, Union
import matplotlib.figure
import numpy as np
import pandas
import torch as th
try:
    from torch.utils.tensorboard import SummaryWriter
    from torch.utils.tensorboard.summary import hparams
except ImportError:
    SummaryWriter = None
try:
    from tqdm import tqdm
except ImportError:
    tqdm = None
DEBUG = 10
INFO = 20
WARN = 30
ERROR = 40
DISABLED = 50


class Video:

    def __init__(self, frames: th.Tensor, fps: float):
        self.frames = frames
        self.fps = fps


class Figure:

    def __init__(self, figure: matplotlib.figure.Figure, close: bool):
        self.figure = figure
        self.close = close


class Image:

    def __init__(self, image: Union[th.Tensor, np.ndarray, str], dataformats: str):
        self.image = image
        self.dataformats = dataformats


class HParam:

    def __init__(self, hparam_dict: Mapping[str, Union[bool, str, float, None]],
                 metric_dict: Mapping[str, float]):
        self.hparam_dict = hparam_dict
        if not metric_dict:
            raise Exception(
                '`metric_dict` must not be empty to display hyperparameters to the HPARAMS tensorboard tab.'
            )
        self.metric_dict = metric_dict


class FormatUnsupportedError(NotImplementedError):

    def __init__(self, unsupported_formats: Sequence[str], value_description: str):
        if len(unsupported_formats) > 1:
            format_str = f"formats {', '.join(unsupported_formats)} are"
        else:
            format_str = f'format {unsupported_formats[0]} is'
        super().__init__(
            f"The {format_str} not supported for the {value_description} value logged.\nYou can exclude formats via the `exclude` parameter of the logger's `record` function."
        )


class KVWriter:

    def write(self,
              key_values: Dict[str, Any],
              key_excluded: Dict[str, Tuple[str, ...]],
              step: int = 0) -> None:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError


class SeqWriter:

    def write_sequence(self, sequence: List[str]) -> None:
        raise NotImplementedError


class HumanOutputFormat(KVWriter, SeqWriter):

    def __init__(self, filename_or_file: Union[str, TextIO], max_length: int = 36):
        self.max_length = max_length
        if isinstance(filename_or_file, str):
            self.file = open(filename_or_file, 'w')
            self.own_file = True
        elif isinstance(filename_or_file, TextIOBase) or hasattr(filename_or_file, 'write'):
            self.file = filename_or_file
            self.own_file = False
        else:
            raise ValueError(f'Expected file or str, got {filename_or_file}')

    def write(self,
              key_values: Dict[str, Any],
              key_excluded: Dict[str, Tuple[str, ...]],
              step: int = 0) -> None:
        key2str = {}
        tag = ''
        for ((key, value), (_, excluded)) in zip(sorted(key_values.items()),
                                                 sorted(key_excluded.items())):
            if excluded is not None and ('stdout' in excluded or 'log' in excluded):
                continue
            elif isinstance(value, Video):
                raise FormatUnsupportedError(['stdout', 'log'], 'video')
            elif isinstance(value, Figure):
                raise FormatUnsupportedError(['stdout', 'log'], 'figure')
            elif isinstance(value, Image):
                raise FormatUnsupportedError(['stdout', 'log'], 'image')
            elif isinstance(value, HParam):
                raise FormatUnsupportedError(['stdout', 'log'], 'hparam')
            elif isinstance(value, float):
                value_str = f'{value:<8.3g}'
            else:
                value_str = str(value)
            if key.find('/') > 0:
                tag = key[:key.find('/') + 1]
                key2str[tag, self._truncate(tag)] = ''
            if len(tag) > 0 and tag in key:
                key = f"{'':3}{key[len(tag):]}"
            truncated_key = self._truncate(key)
            if (tag, truncated_key) in key2str:
                raise ValueError(
                    f"Key '{key}' truncated to '{truncated_key}' that already exists. Consider increasing `max_length`."
                )
            key2str[tag, truncated_key] = self._truncate(value_str)
        if len(key2str) == 0:
            warnings.warn('Tried to write empty key-value dict')
            return
        else:
            tagless_keys = map(lambda x: x[1], key2str.keys())
            key_width = max(map(len, tagless_keys))
            val_width = max(map(len, key2str.values()))
        dashes = '-' * (key_width + val_width + 7)
        lines = [dashes]
        for ((_, key), value) in key2str.items():
            key_space = ' ' * (key_width - len(key))
            val_space = ' ' * (val_width - len(value))
            lines.append(f'| {key}{key_space} | {value}{val_space} |')
        lines.append(dashes)
        if tqdm is not None and hasattr(self.file, 'name') and (self.file.name == '<stdout>'):
            tqdm.write('\n'.join(lines) + '\n', file=sys.stdout, end='')
        else:
            self.file.write('\n'.join(lines) + '\n')
        self.file.flush()

    def _truncate(self, string: str) -> str:
        if len(string) > self.max_length:
            string = string[:self.max_length - 3] + '...'
        return string

    def write_sequence(self, sequence: List[str]) -> None:
        for (i, elem) in enumerate(sequence):
            self.file.write(elem)
            if i < len(sequence) - 1:
                self.file.write(' ')
        self.file.write('\n')
        self.file.flush()

    def close(self) -> None:
        if self.own_file:
            self.file.close()


def filter_excluded_keys(key_values: Dict[str, Any], key_excluded: Dict[str, Tuple[str, ...]],
                         _format: str) -> Dict[str, Any]:

    def is_excluded(key: str) -> bool:
        return key in key_excluded and key_excluded[key] is not None and (_format
                                                                          in key_excluded[key])

    return {key: value for (key, value) in key_values.items() if not is_excluded(key)}


class JSONOutputFormat(KVWriter):

    def __init__(self, filename: str):
        self.file = open(filename, 'w')

    def write(self,
              key_values: Dict[str, Any],
              key_excluded: Dict[str, Tuple[str, ...]],
              step: int = 0) -> None:

        def cast_to_json_serializable(value: Any):
            if isinstance(value, Video):
                raise FormatUnsupportedError(['json'], 'video')
            if isinstance(value, Figure):
                raise FormatUnsupportedError(['json'], 'figure')
            if isinstance(value, Image):
                raise FormatUnsupportedError(['json'], 'image')
            if isinstance(value, HParam):
                raise FormatUnsupportedError(['json'], 'hparam')
            if hasattr(value, 'dtype'):
                if value.shape == () or len(value) == 1:
                    return float(value.item())
                else:
                    return value.tolist()
            return value

        key_values = {
            key: cast_to_json_serializable(value)
            for (key, value) in filter_excluded_keys(key_values, key_excluded, 'json').items()
        }
        self.file.write(json.dumps(key_values) + '\n')
        self.file.flush()

    def close(self) -> None:
        self.file.close()


class CSVOutputFormat(KVWriter):

    def __init__(self, filename: str):
        self.file = open(filename, 'w+t')
        self.keys: List[str] = []
        self.separator = ','
        self.quotechar = '"'

    def write(self,
              key_values: Dict[str, Any],
              key_excluded: Dict[str, Tuple[str, ...]],
              step: int = 0) -> None:
        key_values = filter_excluded_keys(key_values, key_excluded, 'csv')
        extra_keys = key_values.keys() - self.keys
        if extra_keys:
            self.keys.extend(extra_keys)
            self.file.seek(0)
            lines = self.file.readlines()
            self.file.seek(0)
            for (i, key) in enumerate(self.keys):
                if i > 0:
                    self.file.write(',')
                self.file.write(key)
            self.file.write('\n')
            for line in lines[1:]:
                self.file.write(line[:-1])
                self.file.write(self.separator * len(extra_keys))
                self.file.write('\n')
        for (i, key) in enumerate(self.keys):
            if i > 0:
                self.file.write(',')
            value = key_values.get(key)
            if isinstance(value, Video):
                raise FormatUnsupportedError(['csv'], 'video')
            elif isinstance(value, Figure):
                raise FormatUnsupportedError(['csv'], 'figure')
            elif isinstance(value, Image):
                raise FormatUnsupportedError(['csv'], 'image')
            elif isinstance(value, HParam):
                raise FormatUnsupportedError(['csv'], 'hparam')
            elif isinstance(value, str):
                value = value.replace(self.quotechar, self.quotechar + self.quotechar)
                self.file.write(self.quotechar + value + self.quotechar)
            elif value is not None:
                self.file.write(str(value))
        self.file.write('\n')
        self.file.flush()

    def close(self) -> None:
        self.file.close()


class TensorBoardOutputFormat(KVWriter):

    def __init__(self, folder: str):
        assert SummaryWriter is not None, 'tensorboard is not installed, you can use `pip install tensorboard` to do so'
        self.writer = SummaryWriter(log_dir=folder)
        self._is_closed = False

    def write(self,
              key_values: Dict[str, Any],
              key_excluded: Dict[str, Tuple[str, ...]],
              step: int = 0) -> None:
        assert not self._is_closed, 'The SummaryWriter was closed, please re-create one.'
        for ((key, value), (_, excluded)) in zip(sorted(key_values.items()),
                                                 sorted(key_excluded.items())):
            if excluded is not None and 'tensorboard' in excluded:
                continue
            if isinstance(value, np.ScalarType):
                if isinstance(value, str):
                    self.writer.add_text(key, value, step)
                else:
                    self.writer.add_scalar(key, value, step)
            if isinstance(value, th.Tensor):
                self.writer.add_histogram(key, value, step)
            if isinstance(value, Video):
                self.writer.add_video(key, value.frames, step, value.fps)
            if isinstance(value, Figure):
                self.writer.add_figure(key, value.figure, step, close=value.close)
            if isinstance(value, Image):
                self.writer.add_image(key, value.image, step, dataformats=value.dataformats)
            if isinstance(value, HParam):
                (experiment, session_start_info,
                 session_end_info) = hparams(value.hparam_dict, metric_dict=value.metric_dict)
                self.writer.file_writer.add_summary(experiment)
                self.writer.file_writer.add_summary(session_start_info)
                self.writer.file_writer.add_summary(session_end_info)
        self.writer.flush()

    def close(self) -> None:
        if self.writer:
            self.writer.close()
            self._is_closed = True


def make_output_format(_format: str, log_dir: str, log_suffix: str = '') -> KVWriter:
    os.makedirs(log_dir, exist_ok=True)
    if _format == 'stdout':
        return HumanOutputFormat(sys.stdout)
    elif _format == 'log':
        return HumanOutputFormat(os.path.join(log_dir, f'log{log_suffix}.txt'))
    elif _format == 'json':
        return JSONOutputFormat(os.path.join(log_dir, f'progress{log_suffix}.json'))
    elif _format == 'csv':
        return CSVOutputFormat(os.path.join(log_dir, f'progress{log_suffix}.csv'))
    elif _format == 'tensorboard':
        return TensorBoardOutputFormat(log_dir)
    else:
        raise ValueError(f'Unknown format specified: {_format}')


class Logger:

    def __init__(self, folder: Optional[str], output_formats: List[KVWriter]):
        self.name_to_value: Dict[str, float] = defaultdict(float)
        self.name_to_count: Dict[str, int] = defaultdict(int)
        self.name_to_excluded: Dict[str, Tuple[str, ...]] = {}
        self.level = INFO
        self.dir = folder
        self.output_formats = output_formats

    @staticmethod
    def to_tuple(string_or_tuple: Optional[Union[str, Tuple[str, ...]]]) -> Tuple[str, ...]:
        if string_or_tuple is None:
            return ('', )
        if isinstance(string_or_tuple, tuple):
            return string_or_tuple
        return (string_or_tuple, )

    def record(self,
               key: str,
               value: Any,
               exclude: Optional[Union[str, Tuple[str, ...]]] = None) -> None:
        self.name_to_value[key] = value
        self.name_to_excluded[key] = self.to_tuple(exclude)

    def record_mean(self,
                    key: str,
                    value: Optional[float],
                    exclude: Optional[Union[str, Tuple[str, ...]]] = None) -> None:
        if value is None:
            return
        (old_val, count) = (self.name_to_value[key], self.name_to_count[key])
        self.name_to_value[key] = old_val * count / (count + 1) + value / (count + 1)
        self.name_to_count[key] = count + 1
        self.name_to_excluded[key] = self.to_tuple(exclude)

    def dump(self, step: int = 0) -> None:
        if self.level == DISABLED:
            return
        for _format in self.output_formats:
            if isinstance(_format, KVWriter):
                _format.write(self.name_to_value, self.name_to_excluded, step)
        self.name_to_value.clear()
        self.name_to_count.clear()
        self.name_to_excluded.clear()

    def log(self, *args, level: int = INFO) -> None:
        if self.level <= level:
            self._do_log(args)

    def debug(self, *args) -> None:
        self.log(*args, level=DEBUG)

    def info(self, *args) -> None:
        self.log(*args, level=INFO)

    def warn(self, *args) -> None:
        self.log(*args, level=WARN)

    def error(self, *args) -> None:
        self.log(*args, level=ERROR)

    def set_level(self, level: int) -> None:
        self.level = level

    def get_dir(self) -> Optional[str]:
        return self.dir

    def close(self) -> None:
        for _format in self.output_formats:
            _format.close()

    def _do_log(self, args: Tuple[Any, ...]) -> None:
        for _format in self.output_formats:
            if isinstance(_format, SeqWriter):
                _format.write_sequence(list(map(str, args)))


def configure(folder: Optional[str] = None, format_strings: Optional[List[str]] = None) -> Logger:
    if folder is None:
        folder = os.getenv('SB3_LOGDIR')
    if folder is None:
        folder = os.path.join(tempfile.gettempdir(),
                              datetime.datetime.now().strftime('SB3-%Y-%m-%d-%H-%M-%S-%f'))
    assert isinstance(folder, str)
    os.makedirs(folder, exist_ok=True)
    log_suffix = ''
    if format_strings is None:
        format_strings = os.getenv('SB3_LOG_FORMAT', 'stdout,log,csv').split(',')
    format_strings = list(filter(None, format_strings))
    output_formats = [make_output_format(f, folder, log_suffix) for f in format_strings]
    logger = Logger(folder=folder, output_formats=output_formats)
    if len(format_strings) > 0 and format_strings != ['stdout']:
        logger.log(f'Logging to {folder}')
    return logger


def read_json(filename: str) -> pandas.DataFrame:
    data = []
    with open(filename) as file_handler:
        for line in file_handler:
            data.append(json.loads(line))
    return pandas.DataFrame(data)


def read_csv(filename: str) -> pandas.DataFrame:
    return pandas.read_csv(filename, index_col=None, comment='#')
