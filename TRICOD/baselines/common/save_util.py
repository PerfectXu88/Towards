import base64
import functools
import io
import json
import os
import pathlib
import pickle
import warnings
import zipfile
from typing import Any, Dict, Optional, Tuple, Union
import cloudpickle
import torch as th
import TRICOD.baselines as sb3
from TRICOD.baselines.common.type_aliases import TensorDict
from TRICOD.baselines.common.utils import get_device, get_system_info


def recursive_getattr(obj: Any, attr: str, *args) -> Any:

    def _getattr(obj: Any, attr: str) -> Any:
        return getattr(obj, attr, *args)

    return functools.reduce(_getattr, [obj, *attr.split('.')])


def recursive_setattr(obj: Any, attr: str, val: Any) -> None:
    (pre, _, post) = attr.rpartition('.')
    return setattr(recursive_getattr(obj, pre) if pre else obj, post, val)


def is_json_serializable(item: Any) -> bool:
    json_serializable = True
    try:
        _ = json.dumps(item)
    except TypeError:
        json_serializable = False
    return json_serializable


def data_to_json(data: Dict[str, Any]) -> str:
    serializable_data = {}
    for (data_key, data_item) in data.items():
        if is_json_serializable(data_item):
            serializable_data[data_key] = data_item
        else:
            base64_encoded = base64.b64encode(cloudpickle.dumps(data_item)).decode()
            cloudpickle_serialization = {
                ':type:': str(type(data_item)),
                ':serialized:': base64_encoded
            }
            if hasattr(data_item, '__dict__') or isinstance(data_item, dict):
                item_generator = data_item.items if isinstance(data_item,
                                                               dict) else data_item.__dict__.items
                for (variable_name, variable_item) in item_generator():
                    if is_json_serializable(variable_item):
                        cloudpickle_serialization[variable_name] = variable_item
                    else:
                        cloudpickle_serialization[variable_name] = str(variable_item)
            serializable_data[data_key] = cloudpickle_serialization
    json_string = json.dumps(serializable_data, indent=4)
    return json_string


def json_to_data(json_string: str,
                 custom_objects: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if custom_objects is not None and (not isinstance(custom_objects, dict)):
        raise ValueError('custom_objects argument must be a dict or None')
    json_dict = json.loads(json_string)
    return_data = {}
    for (data_key, data_item) in json_dict.items():
        if custom_objects is not None and data_key in custom_objects.keys():
            return_data[data_key] = custom_objects[data_key]
        elif isinstance(data_item, dict) and ':serialized:' in data_item.keys():
            serialization = data_item[':serialized:']
            try:
                base64_object = base64.b64decode(serialization.encode())
                deserialized_object = cloudpickle.loads(base64_object)
            except (RuntimeError, TypeError, AttributeError) as e:
                warnings.warn(
                    f'Could not deserialize object {data_key}. Consider using `custom_objects` argument to replace this object.\nException: {e}'
                )
            else:
                return_data[data_key] = deserialized_object
        else:
            return_data[data_key] = data_item
    return return_data


@functools.singledispatch
def open_path(
        path: Union[str, pathlib.Path, io.BufferedIOBase],
        mode: str,
        verbose: int = 0,
        suffix: Optional[str] = None) -> Union[io.BufferedWriter, io.BufferedReader, io.BytesIO]:
    allowed_types = (io.BufferedWriter, io.BufferedReader, io.BytesIO, io.BufferedRandom)
    if not isinstance(path, allowed_types):
        raise TypeError(f'Path {path} parameter has invalid type: expected one of {allowed_types}.')
    if path.closed:
        raise ValueError(f'File stream {path} is closed.')
    mode = mode.lower()
    try:
        mode = {'write': 'w', 'read': 'r', 'w': 'w', 'r': 'r'}[mode]
    except KeyError as e:
        raise ValueError("Expected mode to be either 'w' or 'r'.") from e
    if 'w' == mode and (not path.writable()) or ('r' == mode and (not path.readable())):
        error_msg = 'writable' if 'w' == mode else 'readable'
        raise ValueError(f'Expected a {error_msg} file.')
    return path


@open_path.register(str)
def open_path_str(path: str,
                  mode: str,
                  verbose: int = 0,
                  suffix: Optional[str] = None) -> io.BufferedIOBase:
    return open_path_pathlib(pathlib.Path(path), mode, verbose, suffix)


@open_path.register(pathlib.Path)
def open_path_pathlib(path: pathlib.Path,
                      mode: str,
                      verbose: int = 0,
                      suffix: Optional[str] = None) -> io.BufferedIOBase:
    if mode not in ('w', 'r'):
        raise ValueError("Expected mode to be either 'w' or 'r'.")
    if mode == 'r':
        try:
            return open_path(path.open('rb'), mode, verbose, suffix)
        except FileNotFoundError as error:
            if suffix is not None and suffix != '':
                newpath = pathlib.Path(f'{path}.{suffix}')
                if verbose >= 2:
                    warnings.warn(f"Path '{path}' not found. Attempting {newpath}.")
                (path, suffix) = (newpath, None)
            else:
                raise error
    else:
        try:
            if path.suffix == '' and suffix is not None and (suffix != ''):
                path = pathlib.Path(f'{path}.{suffix}')
            if path.exists() and path.is_file() and (verbose >= 2):
                warnings.warn(f"Path '{path}' exists, will overwrite it.")
            return open_path(path.open('wb'), mode, verbose, suffix)
        except IsADirectoryError:
            warnings.warn(f"Path '{path}' is a folder. Will save instead to {path}_2")
            path = pathlib.Path(f'{path}_2')
        except FileNotFoundError:
            warnings.warn(f"Path '{path.parent}' does not exist. Will create it.")
            path.parent.mkdir(exist_ok=True, parents=True)
    return open_path_pathlib(path, mode, verbose, suffix)


def save_to_zip_file(save_path: Union[str, pathlib.Path, io.BufferedIOBase],
                     data: Optional[Dict[str, Any]] = None,
                     params: Optional[Dict[str, Any]] = None,
                     pytorch_variables: Optional[Dict[str, Any]] = None,
                     verbose: int = 0) -> None:
    file = open_path(save_path, 'w', verbose=0, suffix='zip')
    if data is not None:
        serialized_data = data_to_json(data)
    with zipfile.ZipFile(file, mode='w') as archive:
        if data is not None:
            archive.writestr('data', serialized_data)
        if pytorch_variables is not None:
            with archive.open('pytorch_variables.pth', mode='w',
                              force_zip64=True) as pytorch_variables_file:
                th.save(pytorch_variables, pytorch_variables_file)
        if params is not None:
            for (file_name, dict_) in params.items():
                with archive.open(file_name + '.pth', mode='w', force_zip64=True) as param_file:
                    th.save(dict_, param_file)
        archive.writestr('_stable_baselines3_version', sb3.__version__)
        archive.writestr('system_info.txt', get_system_info(print_info=False)[1])
    if isinstance(save_path, (str, pathlib.Path)):
        file.close()


def save_to_pkl(path: Union[str, pathlib.Path, io.BufferedIOBase],
                obj: Any,
                verbose: int = 0) -> None:
    file = open_path(path, 'w', verbose=verbose, suffix='pkl')
    pickle.dump(obj, file, protocol=pickle.HIGHEST_PROTOCOL)
    if isinstance(path, (str, pathlib.Path)):
        file.close()


def load_from_pkl(path: Union[str, pathlib.Path, io.BufferedIOBase], verbose: int = 0) -> Any:
    file = open_path(path, 'r', verbose=verbose, suffix='pkl')
    obj = pickle.load(file)
    if isinstance(path, (str, pathlib.Path)):
        file.close()
    return obj


def load_from_zip_file(
    load_path: Union[str, pathlib.Path, io.BufferedIOBase],
    load_data: bool = True,
    custom_objects: Optional[Dict[str, Any]] = None,
    device: Union[th.device, str] = 'auto',
    verbose: int = 0,
    print_system_info: bool = False
) -> Tuple[Optional[Dict[str, Any]], TensorDict, Optional[TensorDict]]:
    file = open_path(load_path, 'r', verbose=verbose, suffix='zip')
    device = get_device(device=device)
    try:
        with zipfile.ZipFile(file) as archive:
            namelist = archive.namelist()
            data = None
            pytorch_variables = None
            params = {}
            if print_system_info:
                if 'system_info.txt' in namelist:
                    print('== SAVED MODEL SYSTEM INFO ==')
                    print(archive.read('system_info.txt').decode())
                else:
                    warnings.warn(
                        'The model was saved with SB3 <= 1.2.0 and thus cannot print system information.',
                        UserWarning)
            if 'data' in namelist and load_data:
                json_data = archive.read('data').decode()
                data = json_to_data(json_data, custom_objects=custom_objects)
            pth_files = [
                file_name for file_name in namelist if os.path.splitext(file_name)[1] == '.pth'
            ]
            for file_path in pth_files:
                with archive.open(file_path, mode='r') as param_file:
                    file_content = io.BytesIO()
                    file_content.write(param_file.read())
                    file_content.seek(0)
                    th_object = th.load(file_content, map_location=device, weights_only=False)
                    if file_path == 'pytorch_variables.pth' or file_path == 'tensors.pth':
                        pytorch_variables = th_object
                    else:
                        params[os.path.splitext(file_path)[0]] = th_object
    except zipfile.BadZipFile as e:
        raise ValueError(f"Error: the file {load_path} wasn't a zip-file") from e
    finally:
        if isinstance(load_path, (str, pathlib.Path)):
            file.close()
    return (data, params, pytorch_variables)
