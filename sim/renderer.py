# Renders the simulation top-down in pygame with detailed cars, animated pedestrian, and HUD.
# All 4 road types (intersection, highway, urban, construction) have distinct visual designs.

import math
import pygame
import numpy as np

WIDTH, HEIGHT = 900, 600
FPS = 30

COLORS = {
    "bg": (18, 18, 28),
    "road": (45, 45, 55),
    "lane": (200, 200, 200),
    "sidewalk": (80, 75, 70),
    "ego": (26, 95, 168),
    "obstacle": (192, 57, 43),
    "neutral": (74, 85, 104),
    "aggressive": (106, 61, 138),
    "pedestrian": (245, 200, 66),
    "danger_fill": (255, 0, 0, 50),
    "hud_dark": (10, 10, 20, 200),
    "barrier": (255, 140, 0),
    "construction_zone": (255, 165, 0, 40),
}


class Renderer:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("CruiseLab — AV Adversarial Simulation")
        self.clock = pygame.time.Clock()
        self.font_sm = pygame.font.SysFont("monospace", 11)
        self.font_md = pygame.font.SysFont("monospace", 14, bold=True)
        self.font_lg = pygame.font.SysFont("monospace", 18, bold=True)
        self.tick = 0

    # ── Road drawing ────────────────────────────────────────────────────────────

    def _draw_highway(self, surf):
        surf.fill(COLORS["bg"])
        road_rect = pygame.Rect(0, HEIGHT // 2 - 90, WIDTH, 180)
        pygame.draw.rect(surf, COLORS["road"], road_rect)
        # Solid edges
        pygame.draw.line(surf, COLORS["lane"], (0, HEIGHT // 2 - 90), (WIDTH, HEIGHT // 2 - 90), 3)
        pygame.draw.line(surf, COLORS["lane"], (0, HEIGHT // 2 + 90), (WIDTH, HEIGHT // 2 + 90), 3)
        # Dashed center lines
        for x in range(0, WIDTH, 40):
            pygame.draw.line(surf, COLORS["lane"], (x, HEIGHT // 2 - 30), (x + 20, HEIGHT // 2 - 30), 2)
            pygame.draw.line(surf, COLORS["lane"], (x, HEIGHT // 2 + 30), (x + 20, HEIGHT // 2 + 30), 2)
        # Guardrail suggestion
        for x in range(0, WIDTH, 8):
            pygame.draw.line(surf, (100, 100, 100), (x, HEIGHT // 2 - 94), (x + 4, HEIGHT // 2 - 94), 2)
            pygame.draw.line(surf, (100, 100, 100), (x, HEIGHT // 2 + 94), (x + 4, HEIGHT // 2 + 94), 2)

    def _draw_intersection(self, surf):
        surf.fill(COLORS["bg"])
        cx, cy = WIDTH // 2, HEIGHT // 2
        lane_w = 80
        # Sidewalks
        pygame.draw.rect(surf, COLORS["sidewalk"], (0, 0, WIDTH, cy - lane_w))
        pygame.draw.rect(surf, COLORS["sidewalk"], (0, cy + lane_w, WIDTH, cy - lane_w))
        pygame.draw.rect(surf, COLORS["sidewalk"], (0, 0, cx - lane_w, HEIGHT))
        pygame.draw.rect(surf, COLORS["sidewalk"], (cx + lane_w, 0, cx - lane_w, HEIGHT))
        # Road strips
        pygame.draw.rect(surf, COLORS["road"], (0, cy - lane_w, WIDTH, lane_w * 2))
        pygame.draw.rect(surf, COLORS["road"], (cx - lane_w, 0, lane_w * 2, HEIGHT))
        # Box junction
        pygame.draw.rect(surf, (80, 70, 20), (cx - lane_w, cy - lane_w, lane_w * 2, lane_w * 2))
        pygame.draw.rect(surf, (200, 180, 0), (cx - lane_w, cy - lane_w, lane_w * 2, lane_w * 2), 2)
        # Lane markings
        pygame.draw.line(surf, COLORS["lane"], (cx, 0), (cx, cy - lane_w), 2)
        pygame.draw.line(surf, COLORS["lane"], (cx, cy + lane_w), (cx, HEIGHT), 2)
        pygame.draw.line(surf, COLORS["lane"], (0, cy), (cx - lane_w, cy), 2)
        pygame.draw.line(surf, COLORS["lane"], (cx + lane_w, cy), (WIDTH, cy), 2)
        # Traffic light
        self._draw_traffic_light(surf, cx + lane_w + 15, cy - lane_w - 60)

    def _draw_urban(self, surf):
        surf.fill(COLORS["bg"])
        road_rect = pygame.Rect(0, HEIGHT // 2 - 70, WIDTH, 140)
        pygame.draw.rect(surf, COLORS["road"], road_rect)
        pygame.draw.rect(surf, COLORS["sidewalk"], (0, HEIGHT // 2 - 100, WIDTH, 30))
        pygame.draw.rect(surf, COLORS["sidewalk"], (0, HEIGHT // 2 + 70, WIDTH, 30))
        # Center line
        for x in range(0, WIDTH, 30):
            pygame.draw.line(surf, COLORS["lane"], (x, HEIGHT // 2), (x + 15, HEIGHT // 2), 2)
        # Parked cars on sides
        for x in range(60, WIDTH - 80, 120):
            pygame.draw.rect(surf, COLORS["neutral"], (x, HEIGHT // 2 - 98, 70, 28))
            pygame.draw.rect(surf, COLORS["neutral"], (x + 40, HEIGHT // 2 + 72, 70, 28))
        # Crosswalk
        for i in range(6):
            pygame.draw.rect(surf, (220, 220, 220), (WIDTH // 2 - 5 + i * 12, HEIGHT // 2 - 70, 8, 140))
        # Truck blocking
        pygame.draw.rect(surf, (80, 50, 30), (WIDTH - 160, HEIGHT // 2 - 65, 110, 50))

    def _draw_construction(self, surf):
        surf.fill(COLORS["bg"])
        road_rect = pygame.Rect(0, HEIGHT // 2 - 70, WIDTH, 140)
        pygame.draw.rect(surf, COLORS["road"], road_rect)
        # Warning zone shading
        zone = pygame.Surface((WIDTH, 140), pygame.SRCALPHA)
        zone.fill((255, 165, 0, 30))
        surf.blit(zone, (0, HEIGHT // 2 - 70))
        # Barriers
        for x in range(20, WIDTH, 50):
            col = COLORS["barrier"] if (x // 50) % 2 == 0 else (255, 255, 255)
            pygame.draw.polygon(surf, col, [(x, HEIGHT // 2 - 70), (x + 12, HEIGHT // 2 - 70),
                                             (x + 8, HEIGHT // 2 - 50), (x + 4, HEIGHT // 2 - 50)])
        # Reduced lane width marking
        for x in range(0, WIDTH, 30):
            pygame.draw.line(surf, (255, 200, 0), (x, HEIGHT // 2 - 20), (x + 15, HEIGHT // 2 - 20), 2)

    def _draw_traffic_light(self, surf, x, y):
        pygame.draw.rect(surf, (30, 30, 30), (x, y, 20, 60), border_radius=4)
        colors = [(200, 0, 0), (200, 200, 0), (0, 200, 0)]
        for i, c in enumerate(colors):
            pygame.draw.circle(surf, c, (x + 10, y + 10 + i * 18), 7)

    def _draw_road(self, surf, road_type):
        fn = {
            "intersection": self._draw_intersection,
            "highway": self._draw_highway,
            "urban": self._draw_urban,
            "construction": self._draw_construction,
        }.get(road_type, self._draw_highway)
        fn(surf)

    # ── Car drawing ─────────────────────────────────────────────────────────────

    def _draw_car(self, surf, x, y, color, label, is_ego=False, angle=0):
        cw, ch = 44, 22
        car_surf = pygame.Surface((cw + 20, ch + 30), pygame.SRCALPHA)
        cx, cy = (cw + 20) // 2, (ch + 30) // 2

        # Body
        body = pygame.Rect(10, cy - ch // 2, cw, ch)
        pygame.draw.rect(car_surf, color, body, border_radius=6)

        # Windshield highlight
        wshield = pygame.Surface((18, ch - 8), pygame.SRCALPHA)
        wshield.fill((180, 220, 255, 180))
        car_surf.blit(wshield, (cw - 8, cy - (ch - 8) // 2))

        # Rear window
        pygame.draw.rect(car_surf, tuple(max(0, c - 40) for c in color),
                         (11, cy - ch // 2 + 4, 12, ch - 8), border_radius=2)

        # Side window strip
        pygame.draw.rect(car_surf, (160, 200, 240, 150),
                         (24, cy - ch // 2 + 3, 16, ch - 6))

        # Headlights
        for dy in [-6, 6]:
            pygame.draw.ellipse(car_surf, (255, 255, 200),
                                (cw + 4, cy + dy - 3, 8, 6))

        # Brake lights
        for dy in [-6, 6]:
            pygame.draw.ellipse(car_surf, (220, 30, 30), (10, cy + dy - 3, 7, 5))

        # AI label on roof
        if is_ego:
            ai_txt = self.font_sm.render("AI", True, (255, 255, 255))
            car_surf.blit(ai_txt, (cx - ai_txt.get_width() // 2, cy - ch // 2 - 12))

        rotated = pygame.transform.rotate(car_surf, -angle)
        surf.blit(rotated, (x - rotated.get_width() // 2, y - rotated.get_height() // 2))

        lbl = self.font_sm.render(label, True, (200, 200, 200))
        surf.blit(lbl, (x - lbl.get_width() // 2, y + 18))

    # ── Pedestrian drawing ───────────────────────────────────────────────────────

    def _draw_pedestrian(self, surf, x, y):
        t = self.tick * 0.15
        color = COLORS["pedestrian"]
        pygame.draw.circle(surf, color, (x, y - 20), 7)  # head
        pygame.draw.line(surf, color, (x, y - 13), (x, y + 5), 2)  # body
        # Arms
        pygame.draw.line(surf, color, (x, y - 8),
                         (x - 8, y - 2 + int(4 * math.sin(t))), 2)
        pygame.draw.line(surf, color, (x, y - 8),
                         (x + 8, y - 2 - int(4 * math.sin(t))), 2)
        # Legs
        pygame.draw.line(surf, color, (x, y + 5),
                         (x - 6, y + 18 + int(5 * math.sin(t))), 2)
        pygame.draw.line(surf, color, (x, y + 5),
                         (x + 6, y + 18 - int(5 * math.sin(t))), 2)
        lbl = self.font_sm.render("pedestrian", True, color)
        surf.blit(lbl, (x - lbl.get_width() // 2, y + 22))

    # ── Danger zone ──────────────────────────────────────────────────────────────

    def _draw_danger_zone(self, surf, x, y):
        r = 46 + int(3 * math.sin(self.tick * 0.2))
        danger_surf = pygame.Surface((r * 2 + 4, r * 2 + 4), pygame.SRCALPHA)
        pygame.draw.circle(danger_surf, (255, 0, 0, 40), (r + 2, r + 2), r)
        # Dashed ring
        for a in range(0, 360, 15):
            if a % 30 < 15:
                rad = math.radians(a)
                px = int((r + 2) + r * math.cos(rad))
                py = int((r + 2) + r * math.sin(rad))
                pygame.draw.circle(danger_surf, (255, 0, 0, 200), (px, py), 3)
        surf.blit(danger_surf, (x - r - 2, y - r - 2))
        alpha = min(255, 100 + int(80 * abs(math.sin(self.tick * 0.1))))
        txt = self.font_md.render("DANGER ZONE", True, (255, 60, 60))
        txt.set_alpha(alpha)
        surf.blit(txt, (x - txt.get_width() // 2, y - r - 22))

    # ── HUD ──────────────────────────────────────────────────────────────────────

    def _draw_hud(self, surf, episode, scenario_name, confidence, near_miss):
        # Top bar
        top = pygame.Surface((WIDTH, 36), pygame.SRCALPHA)
        top.fill((10, 10, 20, 210))
        surf.blit(top, (0, 0))
        ep_txt = self.font_md.render(f"ep {episode}  {scenario_name}", True, (200, 210, 230))
        surf.blit(ep_txt, (10, 9))
        conf_col = (80, 200, 80) if confidence > 0.6 else (220, 180, 0) if confidence > 0.4 else (220, 60, 60)
        conf_txt = self.font_md.render(f"conf {confidence:.2f}", True, conf_col)
        surf.blit(conf_txt, (WIDTH - conf_txt.get_width() - 120, 9))
        if near_miss:
            nm_txt = self.font_md.render("NEAR-MISS", True, (255, 80, 80))
            surf.blit(nm_txt, (WIDTH - nm_txt.get_width() - 10, 9))

        # Bottom bar
        bot = pygame.Surface((WIDTH, 28), pygame.SRCALPHA)
        bot.fill((10, 10, 20, 210))
        surf.blit(bot, (0, HEIGHT - 28))
        legend = "■ AI car  ■ obstacle  ■ neutral  ■ pedestrian"
        leg_txt = self.font_sm.render(legend, True, (160, 160, 180))
        surf.blit(leg_txt, (10, HEIGHT - 20))
        # Confidence bar
        bar_w = 160
        bar_x = WIDTH - bar_w - 10
        pygame.draw.rect(surf, (50, 50, 60), (bar_x, HEIGHT - 22, bar_w, 14), border_radius=4)
        pygame.draw.rect(surf, conf_col, (bar_x, HEIGHT - 22, int(bar_w * confidence), 14), border_radius=4)

    # ── Main render ──────────────────────────────────────────────────────────────

    def render(self, obs, scenario, episode, confidence, near_miss, num_other_vehicles=2):
        self.tick += 1
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False

        surf = self.screen
        road_type = scenario.get("road_type", "highway")
        self._draw_road(surf, road_type)

        # Ego car — center of screen
        ego_x, ego_y = WIDTH // 2 - 80, HEIGHT // 2
        if near_miss:
            self._draw_danger_zone(surf, ego_x + 140, ego_y)
        self._draw_car(surf, ego_x, ego_y, COLORS["ego"], "your AI car", is_ego=True)

        # Obstacle
        obs_x = ego_x + max(60, min(200, int(obs.get("distance_to_obstacle", 80) * 3)))
        self._draw_car(surf, obs_x, ego_y, COLORS["obstacle"], "obstacle")

        # Additional vehicles
        for i in range(num_other_vehicles - 1):
            nx = ego_x - 80 - i * 90
            ny = ego_y + (30 if i % 2 == 0 else -30)
            self._draw_car(surf, nx, ny, COLORS["neutral"], "neutral")

        # Pedestrians
        num_peds = min(scenario.get("num_pedestrians", 0), 3)
        for i in range(num_peds):
            px = ego_x + 60 + i * 50
            py = ego_y - 50 - i * 10
            self._draw_pedestrian(surf, px, py)

        self._draw_hud(surf, episode, scenario.get("name", ""), confidence, near_miss)
        pygame.display.flip()
        self.clock.tick(FPS)
        return True

    def close(self):
        pygame.quit()
