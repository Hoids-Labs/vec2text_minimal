from setuptools import find_packages, setup

with open("requirements.txt") as f:
    requirements = f.readlines()

setup(
    name="vec2text",
    version="0.0.13",
    description="convert embedding vectors back to text",
    author="Jack Morris",
    author_email="jxm3@cornell.edu",
    packages=find_packages(),
    install_requires=requirements,
)
