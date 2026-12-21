"""(v8.55) Run an old script's main() with its own options, after changing some of its functions in this process.

commentary/no_flow_v2.py and voice/tts_v2.py build their ArgumentParser in their `if __name__ == "__main__":` block.
args_of(module, argv) runs that block with main() replaced by a catcher: the options are read exactly as the script
reads them (same defaults), and module.main(args) can then be called on the imported module, whose functions this
folder has replaced (runpy would run a fresh copy, without the replacements). The files are not changed.
"""
import inspect
import sys
import textwrap

HEAD = 'if __name__ == "__main__":'


def args_of(module, argv):
    src = inspect.getsource(module)
    if src.count(HEAD) != 1:
        raise SystemExit(f"{module.__name__}: no single '{HEAD}' block, cannot read its options")
    block = textwrap.dedent(src.split(HEAD, 1)[1])
    got = []
    scope = dict(vars(module))
    scope["main"] = got.append
    old = sys.argv
    sys.argv = [module.__name__] + list(argv)
    try:
        exec(compile(block, module.__file__, "exec"), scope)
    finally:
        sys.argv = old
    if len(got) != 1:
        raise SystemExit(f"{module.__name__}: its main block did not call main(args) once")
    return got[0]
