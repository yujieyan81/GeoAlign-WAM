"""Validate renamed imports and every Hydra task without importing model assets."""
from pathlib import Path
import ast
import importlib.util
import json
import sys

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def module_file(name):
    path = SRC.joinpath(*name.split("."))
    if path.with_suffix(".py").is_file():
        return path.with_suffix(".py")
    if (path / "__init__.py").is_file():
        return path / "__init__.py"
    raise AssertionError(f"Missing local module: {name}")


def main():
    spec = importlib.util.spec_from_file_location(
        "config_resolvers", SRC / "geoalign_wam/utils/config_resolvers.py")
    resolver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(resolver)
    resolver.register_default_resolvers()

    imports = set()
    for folder in [SRC, ROOT / "scripts", ROOT / "data_preparation", ROOT / "experiments"]:
        for path in folder.rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Import):
                    imports.update(a.name for a in node.names if a.name.startswith("geoalign_wam"))
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    if node.module and node.module.startswith("geoalign_wam"):
                        imports.add(node.module)
    for name in imports:
        module_file(name)

    targets = set()
    tasks = sorted(path.stem for path in (ROOT / "configs/task").glob("*.yaml"))
    def collect(value):
        if isinstance(value, dict):
            if isinstance(value.get("_target_"), str):
                targets.add(value["_target_"])
            for child in value.values():
                collect(child)
        elif isinstance(value, list):
            for child in value:
                collect(child)

    for task in tasks:
        with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.3"):
            config = compose(config_name="train", overrides=[f"task={task}"])
            collect(OmegaConf.to_container(config, resolve=True))
    for path in (ROOT / "configs/model").glob("*.yaml"):
        collect(OmegaConf.to_container(OmegaConf.load(path), resolve=False))
    local_targets = sorted(t for t in targets if t.startswith("geoalign_wam."))
    for target in local_targets:
        module, symbol = target.rsplit(".", 1)
        tree = ast.parse(module_file(module).read_text())
        names = {n.name for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}
        assert symbol in names, f"Missing target {target}"
    assert not (SRC / "fastwam").exists(), "Old package must not be installed"
    print(json.dumps({"status": "pass", "tasks_composed": len(tasks),
                      "local_import_modules": len(imports),
                      "local_hydra_targets": local_targets,
                      "full_model_instantiation": False}, indent=2))


if __name__ == "__main__":
    main()
