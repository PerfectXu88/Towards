from typing import List, Tuple, Union, TYPE_CHECKING
import numpy as np
import pygame
from TRICOD.highway_env.road.lane import LineType, AbstractLane
from TRICOD.highway_env.road.road import Road
from TRICOD.highway_env.utils import Vector
from TRICOD.highway_env.vehicle.graphics import VehicleGraphics
from TRICOD.highway_env.vehicle.objects import Obstacle, Landmark
if TYPE_CHECKING:
    from TRICOD.highway_env.vehicle.objects import RoadObject

PositionType = Union[Tuple[float, float], np.ndarray]


class WorldSurface(pygame.Surface):
    BLACK = (0, 0, 0)
    GREY = (100, 100, 100)
    GREEN = (50, 200, 0)
    YELLOW = (200, 200, 0)
    WHITE = (255, 255, 255)
    INITIAL_SCALING = 5.5
    INITIAL_CENTERING = [0.5, 0.5]
    SCALING_FACTOR = 1.3
    MOVING_FACTOR = 0.1

    def __init__(self, size: Tuple[int, int], flags: object, surf: pygame.SurfaceType) -> None:
        super().__init__(size, flags, surf)
        self.origin = np.array([0, 0])
        self.scaling = self.INITIAL_SCALING
        self.centering_position = self.INITIAL_CENTERING

    def pix(self, length: float) -> int:
        return int(length * self.scaling)

    def pos2pix(self, x: float, y: float) -> Tuple[int, int]:
        return (self.pix(x - self.origin[0]), self.pix(y - self.origin[1]))

    def vec2pix(self, vec: PositionType) -> Tuple[int, int]:
        return self.pos2pix(vec[0], vec[1])

    def is_visible(self, vec: PositionType, margin: int = 50) -> bool:
        x, y = self.vec2pix(vec)
        return -margin < x < self.get_width() + margin and -margin < y < self.get_height() + margin

    def move_display_window_to(self, position: PositionType) -> None:
        self.origin = position - np.array([
            self.centering_position[0] * self.get_width() / self.scaling,
            self.centering_position[1] * self.get_height() / self.scaling
        ])

    def handle_event(self, event: pygame.event.EventType) -> None:
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_l:
                self.scaling *= 1 / self.SCALING_FACTOR
            if event.key == pygame.K_o:
                self.scaling *= self.SCALING_FACTOR
            if event.key == pygame.K_m:
                self.centering_position[0] -= self.MOVING_FACTOR
            if event.key == pygame.K_k:
                self.centering_position[0] += self.MOVING_FACTOR


class LaneGraphics(object):
    STRIPE_SPACING: float = 4.33
    STRIPE_LENGTH: float = 3
    STRIPE_WIDTH: float = 0.3

    @classmethod
    def display(cls, lane: AbstractLane, surface: WorldSurface) -> None:
        stripes_count = int(2 * (surface.get_height() + surface.get_width()) /
                            (cls.STRIPE_SPACING * surface.scaling))
        s_origin, _ = lane.local_coordinates(surface.origin)
        s0 = (int(s_origin) // cls.STRIPE_SPACING - stripes_count // 2) * cls.STRIPE_SPACING
        for side in range(2):
            if lane.line_types[side] == LineType.STRIPED:
                cls.striped_line(lane, surface, stripes_count, s0, side)
            elif lane.line_types[side] == LineType.CONTINUOUS:
                cls.continuous_curve(lane, surface, stripes_count, s0, side)
            elif lane.line_types[side] == LineType.CONTINUOUS_LINE:
                cls.continuous_line(lane, surface, stripes_count, s0, side)

    @classmethod
    def striped_line(cls, lane: AbstractLane, surface: WorldSurface, stripes_count: int,
                     longitudinal: float, side: int) -> None:
        starts = longitudinal + np.arange(stripes_count) * cls.STRIPE_SPACING
        ends = longitudinal + np.arange(stripes_count) * cls.STRIPE_SPACING + cls.STRIPE_LENGTH
        lats = [(side - 0.5) * lane.width_at(s) for s in starts]
        cls.draw_stripes(lane, surface, starts, ends, lats)

    @classmethod
    def continuous_curve(cls, lane: AbstractLane, surface: WorldSurface, stripes_count: int,
                         longitudinal: float, side: int) -> None:
        starts = longitudinal + np.arange(stripes_count) * cls.STRIPE_SPACING
        ends = longitudinal + np.arange(stripes_count) * cls.STRIPE_SPACING + cls.STRIPE_SPACING
        lats = [(side - 0.5) * lane.width_at(s) for s in starts]
        cls.draw_stripes(lane, surface, starts, ends, lats)

    @classmethod
    def continuous_line(cls, lane: AbstractLane, surface: WorldSurface, stripes_count: int,
                        longitudinal: float, side: int) -> None:
        starts = [longitudinal + 0 * cls.STRIPE_SPACING]
        ends = [longitudinal + stripes_count * cls.STRIPE_SPACING + cls.STRIPE_LENGTH]
        lats = [(side - 0.5) * lane.width_at(s) for s in starts]
        cls.draw_stripes(lane, surface, starts, ends, lats)

    @classmethod
    def draw_stripes(cls, lane: AbstractLane, surface: WorldSurface, starts: List[float],
                     ends: List[float], lats: List[float]) -> None:
        starts = np.clip(starts, 0, lane.length)
        ends = np.clip(ends, 0, lane.length)
        for k, _ in enumerate(starts):
            if abs(starts[k] - ends[k]) > 0.5 * cls.STRIPE_LENGTH:
                pygame.draw.line(surface, surface.WHITE,
                                 surface.vec2pix(lane.position(starts[k], lats[k])),
                                 surface.vec2pix(lane.position(ends[k], lats[k])),
                                 max(surface.pix(cls.STRIPE_WIDTH), 1))

    @classmethod
    def draw_ground(cls,
                    lane: AbstractLane,
                    surface: WorldSurface,
                    color: Tuple[float],
                    width: float,
                    draw_surface: pygame.Surface = None) -> None:
        draw_surface = draw_surface or surface
        stripes_count = int(2 * (surface.get_height() + surface.get_width()) /
                            (cls.STRIPE_SPACING * surface.scaling))
        s_origin, _ = lane.local_coordinates(surface.origin)
        s0 = (int(s_origin) // cls.STRIPE_SPACING - stripes_count // 2) * cls.STRIPE_SPACING
        dots = []
        for side in range(2):
            longis = np.clip(s0 + np.arange(stripes_count) * cls.STRIPE_SPACING, 0, lane.length)
            lats = [2 * (side - 0.5) * width for _ in longis]
            new_dots = [
                surface.vec2pix(lane.position(longi, lat)) for longi, lat in zip(longis, lats)
            ]
            new_dots = reversed(new_dots) if side else new_dots
            dots.extend(new_dots)
        pygame.draw.polygon(draw_surface, color, dots, 0)


class RoadGraphics(object):

    @staticmethod
    def display(road: Road, surface: WorldSurface) -> None:
        surface.fill(surface.GREY)
        for _from in road.network.graph.keys():
            for _to in road.network.graph[_from].keys():
                for l in road.network.graph[_from][_to]:
                    LaneGraphics.display(l, surface)

    @staticmethod
    def display_traffic(road: Road,
                        surface: WorldSurface,
                        simulation_frequency: int = 15,
                        offscreen: bool = False) -> None:
        if road.record_history:
            for v in road.vehicles:
                VehicleGraphics.display_history(v,
                                                surface,
                                                simulation=simulation_frequency,
                                                offscreen=offscreen)
        for v in road.vehicles:
            VehicleGraphics.display(v, surface, offscreen=offscreen)

    @staticmethod
    def display_road_objects(road: Road, surface: WorldSurface, offscreen: bool = False) -> None:
        for o in road.objects:
            RoadObjectGraphics.display(o, surface, offscreen=offscreen)


class RoadObjectGraphics:
    YELLOW = (200, 200, 0)
    BLUE = (100, 200, 255)
    RED = (255, 100, 100)
    GREEN = (50, 200, 0)
    BLACK = (60, 60, 60)
    DEFAULT_COLOR = YELLOW

    @classmethod
    def display(cls,
                object_: 'RoadObject',
                surface: WorldSurface,
                transparent: bool = False,
                offscreen: bool = False):
        o = object_
        size = max(o.LENGTH, o.WIDTH)
        s = pygame.Surface((max(1, surface.pix(size)), max(1, surface.pix(size))), pygame.SRCALPHA)
        rect = (surface.pix((size - o.LENGTH) / 2), surface.pix(
            (size - o.WIDTH) / 2), surface.pix(o.LENGTH), surface.pix(o.WIDTH))
        color = cls.get_color(o, transparent)
        if getattr(o, "render_shape", None) == "cone":
            center = (s.get_width() // 2, s.get_height() // 2)
            radius = max(1, min(s.get_size()) // 2)
            pygame.draw.circle(s, color, center, radius)
            pygame.draw.circle(s, (245, 245, 245), center, max(1, radius // 2))
        else:
            pygame.draw.rect(s, color, rect, 0)
            if getattr(o, "render_shape", None) == "barrier":
                stripe_width = max(2, surface.pix(o.LENGTH / 5))
                for x in range(int(rect[0]), int(rect[0] + rect[2]), 2 * stripe_width):
                    pygame.draw.rect(
                        s, cls.BLACK,
                        (x, rect[1], min(stripe_width, rect[0] + rect[2] - x), rect[3]))
            pygame.draw.rect(s, cls.BLACK, rect, 1)
        if not offscreen:
            s = pygame.Surface.convert_alpha(s)
        h = o.heading if abs(o.heading) > 2 * np.pi / 180 else 0
        position = surface.pos2pix(o.position[0], o.position[1])
        cls.blit_rotate(surface, s, position, np.rad2deg(-h))

    @staticmethod
    def blit_rotate(surf: pygame.SurfaceType,
                    image: pygame.SurfaceType,
                    pos: Vector,
                    angle: float,
                    origin_pos: Vector = None,
                    show_rect: bool = False) -> None:
        w, h = image.get_size()
        box = [pygame.math.Vector2(p) for p in [(0, 0), (w, 0), (w, -h), (0, -h)]]
        box_rotate = [p.rotate(angle) for p in box]
        min_box = (min(box_rotate, key=lambda p: p[0])[0], min(box_rotate, key=lambda p: p[1])[1])
        max_box = (max(box_rotate, key=lambda p: p[0])[0], max(box_rotate, key=lambda p: p[1])[1])
        if origin_pos is None:
            origin_pos = (w / 2, h / 2)
        pivot = pygame.math.Vector2(origin_pos[0], -origin_pos[1])
        pivot_rotate = pivot.rotate(angle)
        pivot_move = pivot_rotate - pivot
        origin = (pos[0] - origin_pos[0] + min_box[0] - pivot_move[0],
                  pos[1] - origin_pos[1] - max_box[1] + pivot_move[1])
        rotated_image = pygame.transform.rotate(image, angle)
        surf.blit(rotated_image, origin)
        if show_rect:
            pygame.draw.rect(surf, (255, 0, 0), (*origin, *rotated_image.get_size()), 2)

    @classmethod
    def get_color(cls, object_: 'RoadObject', transparent: bool = False):
        color = getattr(object_, "color", cls.DEFAULT_COLOR)
        if isinstance(object_, Obstacle):
            if object_.crashed:
                color = cls.RED
            else:
                color = getattr(object_, "color", cls.YELLOW)
        elif isinstance(object_, Landmark):
            if object_.hit:
                color = cls.GREEN
            else:
                color = cls.BLUE
        if transparent:
            color = (color[0], color[1], color[2], 30)
        return color
