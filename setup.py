"""Enable the CPython stable-ABI kernel, or build a portable Python wheel."""
import os
import sys
from setuptools import Extension, setup

native = os.environ.get("IDOP_PURE_PYTHON") != "1" and sys.implementation.name == "cpython"
if native:
    flags = ["/O2", "/std:c++17", "/EHsc"] if sys.platform == "win32" else ["-O3", "-std=c++17"]
    modules = [
        Extension(
            "idop_rewire." + name, ["idop_rewire/" + source], language="c++",
            define_macros=[("Py_LIMITED_API", "0x030B0000")], py_limited_api=True,
            extra_compile_args=flags,
        )
        for name, source in [("_sweep", "terminal.cpp"), ("_sscr", "sscr.cpp"),
                             ("_higher", "higher.cpp"), ("_point_core", "point_core.cpp")]
    ]
    setup(ext_modules=modules, options={"bdist_wheel": {"py_limited_api": "cp311"}})
else:
    setup()
