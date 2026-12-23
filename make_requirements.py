from importlib.metadata import PackageNotFoundError, version

packages = ["numpy", "pandas", "scikit-learn", "xgboost", "torch",
            "sentence-transformers", "fastapi", "uvicorn", "pydantic", "joblib"]

lines = []
for name in packages:
    try:
        lines.append(f"{name}=={version(name)}")
    except PackageNotFoundError:
        print("NOT INSTALLED:", name)

with open("requirements.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))