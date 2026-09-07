from setuptools import setup, find_packages

__version__ = '0.0.1'
URL = None
install_requires = [
    "matplotlib",
    "networkx",
    "scikit-learn",
    "scipy",
    "jupyter",
    "jupyterlab",
    "tensorboard",
    "gensim", 
    'pandas'
]

setup(
    name='DIDA',
    version=__version__,
    description='DIDA',
    author='mnlab',
    url=URL,
    python_requires='>=3.8',
    install_requires=install_requires,
    packages=find_packages(),
    include_package_data=True,
)


