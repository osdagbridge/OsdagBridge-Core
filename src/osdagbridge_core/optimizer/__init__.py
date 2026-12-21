"""Cost optimization of composite plate-girder bridges (new package; the existing
``osdagbridge.optimization`` prototype is left untouched).

Stage I (:mod:`.stage1`) screens the number of girders and the deck thickness with
approximate (lever-rule) load effects and simplified girder sizing. Stage II
(:mod:`.pso`) optimizes the girder plates, intermediate stiffeners and cross-frames of
the best Stage-I candidates by particle swarm optimization against the complete
OsdagBridge design, with few full analyses; a design is accepted only when its full
analysis passes, and the closest design is repaired when none does.

Data flow::

    Stage1(...).run()                  lever-rule demands -> size_girder -> deck design screen
         |  best (n girders, deck thickness) candidates
         v
    PSO(...).run(stage1_run)           per candidate swarm: frozen-demand checks (stage2.FrozenDemandChecker)
         |                             + full analyses (analysis.analyse_many -> CLI session in a
         |                               spawned process -> PlateGirderBridge.design())
         v
    PSORun  (best verified or repaired design, histories, saved with PSORun.save)

Modules: :mod:`.bridge` (bridge prepared up to the analysis), :mod:`.geometry` (geometric screen),
:mod:`.sizing` (Stage-I sizing), :mod:`.loads` (Stage-I load effects), :mod:`.stage1`, :mod:`.stage2`
(Stage-II variables, grids and the frozen-demand checker), :mod:`.pso`, :mod:`.analysis` (full analyses),
:mod:`.plots`. The GUI (``osdagbridge.desktop``) is never imported; core modules are only called,
never changed.
"""
from .pso import PSO, PSO_VARIABLES, PSORun, PSOSettings
from .sizing import SizedGirder, SizingRules, size_girder
from .stage1 import Stage1, Stage1Bounds, Stage1Result, Stage1Run, UnitCosts
from .stage2 import Stage2Variables

__all__ = ["Stage1", "Stage1Bounds", "Stage1Result", "Stage1Run", "UnitCosts", "SizingRules", "SizedGirder",
           "size_girder", "Stage2Variables", "PSO", "PSO_VARIABLES", "PSOSettings", "PSORun"]
