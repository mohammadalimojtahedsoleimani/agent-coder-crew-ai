def compute_pi_leibniz(n_terms: int) -> float:
    """Compute approximation of pi using Leibniz series with n_terms terms.
    The series is: pi = 4 * sum_{k=0}^{n_terms-1} (-1)^k / (2k+1)
    """
    total = 0.0
    sign = 1.0
    for k in range(n_terms):
        denominator = 2 * k + 1
        total += sign / denominator
        sign = -sign
    return 4.0 * total

if __name__ == "__main__":
    n = 1_000_000
    approx_pi = compute_pi_leibniz(n)
    print(f"Approximation of pi using {n:,} terms: {approx_pi:.15f}")
