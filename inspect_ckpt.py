import torch
ck = torch.load("/Users/alejandrogomez/Documents/LLM/sign_language_gru.pt", map_location="cpu", weights_only=True)
for k, v in ck.items():
    if k == "model_state_dict": continue
    print(k, ":", v)
print()
print("Capas del model_state_dict:")
for k, v in ck["model_state_dict"].items():
    print("  ", k, "->", tuple(v.shape))
