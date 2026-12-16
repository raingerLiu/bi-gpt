"""Validate the research tree and render the offline index. Python 3.11+."""
import argparse
import json
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TREE = ROOT / "tree/tree.toml"
PAGE = ROOT / "index.html"
TEMPLATE = ROOT / "tree/template.html"


def validate(nodes):
    if not isinstance(nodes.get("root"), dict) or "parent" in nodes["root"]:
        raise ValueError("需要唯一的 root 根节点")
    if nodes["root"].get("focus") not in nodes:
        raise ValueError("root.focus 必须指向已有节点")
    seen_dirs = set()
    for key, node in nodes.items():
        if not re.fullmatch(r"[a-z][a-z0-9-]*", key) or not isinstance(node, dict):
            raise ValueError(f"无效的节点 ID 或内容 {key}")
        for field in ("title", "brief", "status", "finding", "next"):
            if not isinstance(node.get(field), str) or not node[field].strip():
                raise ValueError(f"{key} 缺少 {field}")
        path = set()
        current = key
        while current != "root":
            if current in path:
                raise ValueError(f"{key} 的父节点形成循环")
            path.add(current)
            current = nodes[current].get("parent")
            if current not in nodes:
                raise ValueError(f"{key} 找不到父节点 {current}")
        links = node.get("links", {})
        if not isinstance(links, dict):
            raise ValueError(f"{key}.links 必须是表")
        files = list(links.values())
        if "dir" in node:
            directory = node["dir"]
            if not re.fullmatch(rf"projects/{key}-[a-z0-9-]+", directory) or directory in seen_dirs:
                raise ValueError(f"目录应为 projects/{key}-英文短名，且不可重复")
            seen_dirs.add(directory)
            files.append(directory + "/README.md")
        for file in files:
            if not isinstance(file, str) or not re.fullmatch(r"[a-zA-Z0-9_./-]+", file):
                raise ValueError(f"{key} 无效文件路径 {file}")
            p = ROOT / file
            if Path(file).is_absolute() or not p.resolve().is_relative_to(ROOT) or not p.is_file():
                raise ValueError(f"{key} 无法链接仓库内文件 {file}")
    missing = {f"projects/{p.name}" for p in (ROOT / "projects").iterdir()
               if p.is_dir() and not p.name.startswith((".", "_"))} - seen_dirs
    if missing:
        raise ValueError(f"主树尚未登记 {sorted(missing)}")


def load_tree():
    nodes = tomllib.loads(TREE.read_text(encoding="utf-8"))
    validate(nodes)
    return nodes


def render(nodes):
    data = json.dumps(nodes, ensure_ascii=False, indent=2).replace("<", r"\u003c")
    template = TEMPLATE.read_text(encoding="utf-8")
    if template.count("/*TREE_DATA*/") != 1:
        raise ValueError("模板必须有且仅有一个数据插入点")
    return template.replace("/*TREE_DATA*/", data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="只校验，不改动页面")
    args = parser.parse_args()
    try:
        nodes = load_tree()
        page = render(nodes)
    except (ValueError, OSError, TypeError) as exc:
        parser.error(str(exc))
    if args.check:
        if not PAGE.exists() or PAGE.read_text(encoding="utf-8") != page:
            parser.error("index.html 未同步，请运行 python3 tree/build.py")
    else:
        PAGE.write_text(page, encoding="utf-8")
    print(f"OK  {len(nodes)} nodes · {sum('dir' in n for n in nodes.values())} projects · index.html")


if __name__ == "__main__":
    main()
