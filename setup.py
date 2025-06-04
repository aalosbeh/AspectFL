from setuptools import setup, find_packages

setup(
    name="aspectfl",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.20.0",
        "pandas>=1.3.0",
        "matplotlib>=3.4.0",
        "seaborn>=0.11.0",
        "scikit-learn>=1.0.0",
        "networkx>=2.6.0",
        "cryptography>=36.0.0",
    ],
    author="AspectFL Authors",
    author_email="author@example.com",
    description="Aspect-Oriented Programming for Federated Learning",
    keywords="federated-learning, aspect-oriented-programming, FAIR, security",
    url="https://github.com/author/aspectfl",
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
