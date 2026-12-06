class AnalyzerError(Exception):
    pass

class CrossSectionError(AnalyzerError):
    pass

class VehicleDefinitionError(AnalyzerError):
    pass

class VehicleNotFoundError(AnalyzerError, KeyError):
    pass

class NoAdmissibleArrangementError(AnalyzerError, ValueError):
    pass

class InfluenceSurfaceError(AnalyzerError, ValueError):
    pass

class BackendError(AnalyzerError):
    pass

class ModelAlreadyLoadedError(AnalyzerError):
    pass

class OtherLoadsStillActiveError(AnalyzerError):
    pass
