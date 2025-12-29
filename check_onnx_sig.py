import onnx
import sys

model_path = sys.argv[1] if len(sys.argv) > 1 else "blip-image-captioning-base.onnx"
print(f"Loading model: {model_path}\n")
model = onnx.load(model_path)

print("=== Inputs ===")
for i in model.graph.input:
    dims = []
    for d in i.type.tensor_type.shape.dim:
        if d.dim_param:
            dims.append(d.dim_param)
        else:
            dims.append(d.dim_value)
    print(f"{i.name}: {dims}")

print("\n=== Outputs ===")
for o in model.graph.output:
    dims = []
    for d in o.type.tensor_type.shape.dim:
        if d.dim_param:
            dims.append(d.dim_param)
        else:
            dims.append(d.dim_value)
    print(f"{o.name}: {dims}")
