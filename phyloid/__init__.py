"""PhyloID: partial identification of tumor phylogenies under model ambiguity."""

__version__ = "0.10.0.dev0"

from .identify import PhyloIDResult, identify
from .calibration import CalibrationArtifact, calibrate
from .smc import SMCConfig, SMCResult, run_neural_isa_smc, run_tempered_smc
from .anytime_search import (
    AnytimeSearchConfig,
    AnytimeSearchResult,
    run_anytime_best_first_search,
)

from .layered_search import (
    LayeredSearchConfig,
    LayeredSearchResult,
    OracleLegalDistanceResult,
    run_layered_global_frontier_search,
    bounded_multisource_legal_astar,
)

from .stratified_search import (
    StratifiedSearchConfig,
    StratifiedSearchResult,
    run_stratified_layered_search,
    audit_oracle_path_same_child_ranks,
)

from .bridge_audit import (
    BridgeAuditResult,
    audit_all_shortest_bridges,
)

__all__ = [
    "PhyloIDResult",
    "CalibrationArtifact",
    "SMCConfig",
    "SMCResult",
    "identify",
    "calibrate",
    "run_neural_isa_smc",
    "run_tempered_smc",
    "AnytimeSearchConfig",
    "AnytimeSearchResult",
    "run_anytime_best_first_search",
    "LayeredSearchConfig",
    "LayeredSearchResult",
    "OracleLegalDistanceResult",
    "run_layered_global_frontier_search",
    "bounded_multisource_legal_astar",
    "StratifiedSearchConfig",
    "StratifiedSearchResult",
    "run_stratified_layered_search",
    "audit_oracle_path_same_child_ranks",
    "BridgeAuditResult",
    "audit_all_shortest_bridges",
    "ChildFirstSearchConfig",
    "ChildFirstSearchResult",
    "run_child_first_layered_search",
    "RankBandedChildSearchConfig",
    "CandidateProvenanceTable",
    "run_rank_banded_child_search",
    "V090RolloutSearchConfig",
    "V090RolloutSearchResult",
    "run_v090_rollout_search",
]

from .child_first_search import (
    ChildFirstSearchConfig,
    ChildFirstSearchResult,
    run_child_first_layered_search,
)

from .rank_banded_child_search import (
    CandidateProvenanceTable,
    RankBandedChildSearchConfig,
    run_rank_banded_child_search,
)

from .v090_rollout_search import (
    V090RolloutSearchConfig,
    V090RolloutSearchResult,
    run_v090_rollout_search,
)

# Relation-level conformal partial identification (paper-facing API).
from .relation_conformal import (
    RelationCalibrationArtifact,
    RelationEvidence,
    RelationInferenceResult,
    build_relation_evidence,
    calibrate_relation_threshold,
    calibrate_relation_threshold_by_environment,
    infer_relations,
    relation_assertion_summary,
)

__all__.extend([
    "RelationCalibrationArtifact",
    "RelationEvidence",
    "RelationInferenceResult",
    "build_relation_evidence",
    "calibrate_relation_threshold",
    "calibrate_relation_threshold_by_environment",
    "infer_relations",
    "relation_assertion_summary",
])
