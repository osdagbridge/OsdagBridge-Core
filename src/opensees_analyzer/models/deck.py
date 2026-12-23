from opensees_analyzer.errors import CrossSectionError
from opensees_analyzer.utils.constants import ROUND_TO_DECIMALS


class DeckStrip:
    # one named strip across the deck, with its edges from the left
    def __init__(self, name, width_m, z_from_m, z_to_m):
        self.name = name
        self.width_m = width_m
        self.z_from_m = z_from_m
        self.z_to_m = z_to_m

    # carriageway strips carry vehicles
    def carries_traffic(self):
        return self.name.startswith("carriageway")

    # footway and footpath strips carry people
    def carries_pedestrians(self):
        return self.name.startswith(("footway", "footpath"))

class Carriageway:
    # a stretch of road between two kerbs
    def __init__(self, left_m, right_m):
        self.left_m = left_m
        self.right_m = right_m

    # kerb to kerb width
    def width_m(self):
        return round(self.right_m - self.left_m, ROUND_TO_DECIMALS)


class DeckCrossSection:
    # the strips across the deck, left to right, and two site conditions the authority decides (both off unless set): crowd load
    # (IRC:6 cl. 206.1) and congestion of heavy vehicles (cl. 204.4)
    def __init__(self, strips, *, crowd_load=False, congestion=False):
        self.strips = tuple(strips)
        self.crowd_load = crowd_load
        self.congestion = congestion

    # build the strips from {name: width}, laid out left to right
    @staticmethod
    def from_widths(widths, *, crowd_load=False, congestion=False):
        strips = []
        edge_m = 0.0
        for name, width_m in widths.items():
            if width_m < 0:
                raise CrossSectionError(f"{name}: width must not be negative, got {width_m}")
            strips.append(DeckStrip(
                name=name,
                width_m=float(width_m),
                z_from_m=round(edge_m, ROUND_TO_DECIMALS),
                z_to_m=round(edge_m + width_m, ROUND_TO_DECIMALS),
            ))
            edge_m += width_m

        cs = DeckCrossSection(strips, crowd_load=crowd_load, congestion=congestion)
        if not cs.has_carriageway():
            raise CrossSectionError("cross-section has no carriageway")
        return cs

    # edge to edge width of the deck
    def total_width_m(self):
        return round(sum(s.width_m for s in self.strips), ROUND_TO_DECIMALS)

    # is there any road on this deck
    def has_carriageway(self):
        return any(s.carries_traffic() for s in self.strips)

    # all the strips people walk on
    def footways(self):
        return [s for s in self.strips if s.carries_pedestrians()]

    # each road stretch between its kerbs
    def carriageways(self):
        return [Carriageway(left_m=s.z_from_m, right_m=s.z_to_m) for s in self.strips if s.carries_traffic()]
