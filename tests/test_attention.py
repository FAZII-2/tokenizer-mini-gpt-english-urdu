
import torch
import torch.nn.functional as F

from attention import CausalMultiHeadAttention


def test_attention_matches_pytorch():

    device = "cuda" if torch.cuda.is_available() else "cpu"

    test_shapes = [
        (2, 8, 64, 4),
        (1, 12, 128, 8),
        (4, 16, 64, 4)
    ]

    for batch, seq, embed, heads in test_shapes:

        attention = CausalMultiHeadAttention(
            embed_size=embed,
            num_heads=heads
        ).to(device)

        attention.eval()

        x = torch.randn(batch, seq, embed, device=device)

        with torch.no_grad():

            # Manual attention context
            manual_output = attention.manual_attention(x)

            # Generate the same Q, K and V projections
            Q = attention.query(x)
            K = attention.key(x)
            V = attention.value(x)

            Q = Q.view(
                batch, seq, heads, embed // heads
            ).transpose(1, 2)

            K = K.view(
                batch, seq, heads, embed // heads
            ).transpose(1, 2)

            V = V.view(
                batch, seq, heads, embed // heads
            ).transpose(1, 2)

            pytorch_output = F.scaled_dot_product_attention(
                Q, K, V, is_causal=True
            )

        difference = torch.max(
            torch.abs(manual_output - pytorch_output)
        ).item()

        assert difference < 1e-5, (
            f"Attention mismatch: {difference}"
        )

        print(
            f"PASS: Shape {(batch, seq, embed, heads)} | "
            f"Maximum difference: {difference:.8f}"
        )


def test_future_token_independence():

    device = "cuda" if torch.cuda.is_available() else "cpu"

    attention = CausalMultiHeadAttention(
        embed_size=64,
        num_heads=4
    ).to(device)

    attention.eval()

    x1 = torch.randn(1, 8, 64, device=device)
    x2 = x1.clone()

    # Change a future token
    x2[:, 5, :] = torch.randn(1, 64, device=device)

    with torch.no_grad():
        output1 = attention(x1)
        output2 = attention(x2)

    difference = torch.max(
        torch.abs(output1[:, 2, :] - output2[:, 2, :])
    ).item()

    assert difference < 1e-5

    print(
        "PASS: Future-token independence | "
        f"Maximum difference: {difference:.8f}"
    )
