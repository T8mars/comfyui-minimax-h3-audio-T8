"""Load just the installed KJ H3 module and any relative imports it needs."""
import importlib.util
import sys
from types import ModuleType


def load_kj_minimax(path, monkeypatch, request):
    # aa2b5ea imports .model_optimization_nodes. A private package avoids
    # running KJ's global __init__ or replacing another plugin's modules.
    package = ModuleType(f"_t8_test_kj_{id(request)}")
    package.__path__ = [str(path.parent)]
    monkeypatch.setitem(sys.modules, package.__name__, package)

    def remove_siblings():
        for name in tuple(sys.modules):
            if name.startswith(package.__name__ + "."):
                sys.modules.pop(name, None)

    request.addfinalizer(remove_siblings)
    spec = importlib.util.spec_from_file_location(package.__name__ + ".minimax_nodes", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module
