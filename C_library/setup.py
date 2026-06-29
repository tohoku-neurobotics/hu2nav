from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy

ext_modules = [
    Extension(
        name="motion_plan_lib_opt",  # This removes the 'C_library.' prefix requirement
        sources=["motion_plan_lib_opt.pyx"],
        include_dirs=[numpy.get_include()],
    )
]

setup(
    ext_modules=cythonize(ext_modules, annotate=False),
)