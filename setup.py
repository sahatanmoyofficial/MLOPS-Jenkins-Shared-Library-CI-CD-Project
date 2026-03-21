from setuptools import setup,find_packages

with open("requirements.txt") as f:
    requirements = f.read().splitlines()

setup(
    name="MLOPS-Jenkins-Shared-Library-CI-CD-Project",
    version="0.1",
    author="Tanmoy Saha",
    packages=find_packages(),
    install_requires = requirements,
)