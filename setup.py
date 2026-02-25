from setuptools import setup, find_packages

setup(
    name="distributed-ai-training",
    version="1.0.0",
    description="A professional distributed deep learning training framework with PyTorch model parallelism",
    author="AI Training Team",
    author_email="team@example.com",
    python_requires=">=3.8",
    packages=find_packages(),
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "torchaudio>=2.0.0",
        "numpy>=1.23.0",
        "pyyaml>=6.0",
        "tensorboard>=2.10.0",
        "tqdm>=4.64.0",
        "scikit-learn>=1.1.0",
        "Pillow>=9.0.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "pytest-cov>=4.0.0",
        ]
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
)
