from setuptools import setup, find_packages

setup(
    name="marl_project",
    version="0.1.0",
    description="Multi-Agent Reinforcement Learning — IPPO & MADDPG on PettingZoo MPE",
    author="Akshit",
    packages=find_packages(exclude=["tests*", "notebooks*", "scripts*"]),
    python_requires=">=3.10",
    install_requires=[
        "pettingzoo>=1.26.0",
        "mpe2>=1.1.0",
        "gymnasium>=0.29.0",
        # supersuit is optional (requires MSVC on Windows) — install separately if needed
        "torch>=2.2.0",
        "omegaconf>=2.3.0",
        "tensorboard>=2.16.0",
        "matplotlib>=3.8.0",
        "numpy>=1.26.0",
        "tqdm>=4.66.0",
        "rich>=13.7.0",
        "pandas>=2.1.0",
    ],
)
