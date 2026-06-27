from setuptools import setup, find_packages

setup(
    name="xai-dr-earlydetect",
    version="1.0.0",
    packages=find_packages(),
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "fastapi>=0.100.0",
        "uvicorn>=0.23.0",
        "gradio>=3.40.0",
        "opencv-python>=4.8.0",
        "pytorch-grad-cam>=1.4.6",
    ],
    author="Your Name",
    description="Explainable AI for Diabetic Retinopathy Detection",
    python_requires=">=3.8",
)