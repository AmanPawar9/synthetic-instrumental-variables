import torch

def custom_iv_loss(s, T, Y, lambda_val):
    """
    Calculates the custom loss for training the instrument synthesizer.

    The loss is a weighted sum of two components:
    1. Relevance Loss: Encourages high correlation between the synthetic instrument (s)
       and the treatment (T). Implemented as the negative squared covariance.
    2. Exogeneity Loss: Encourages zero correlation between 's' and the error term
       of the outcome model. We approximate the error term by taking the residuals
       of a simple linear regression of Y on T.

    Args:
        s (torch.Tensor): The synthetic instrument, shape (N, 1).
        T (torch.Tensor): The treatment variable, shape (N, 1).
        Y (torch.Tensor): The outcome variable, shape (N, 1).
        lambda_val (float): The weight for the exogeneity loss component.

    Returns:
        tuple: A tuple containing:
            - total_loss (torch.Tensor): The final combined loss.
            - relevance_loss (torch.Tensor): The relevance component of the loss.
            - exogeneity_loss (torch.Tensor): The exogeneity component of the loss.
    """
    # --- 1. Relevance Loss (Maximize Cov(s, T)) ---
    # We use negative squared covariance. Minimizing this maximizes the magnitude of covariance.
    s_mean = torch.mean(s)
    T_mean = torch.mean(T)
    cov_st = torch.mean((s - s_mean) * (T - T_mean))
    relevance_loss = - (cov_st ** 2)

    # --- 2. Exogeneity Loss (Minimize Cov(s, Y_residuals)) ---
    # First, find the residuals of Y regressed on T: e = Y - (beta * T + alpha)
    # Using torch.linalg.lstsq for stable regression
    X_reg = torch.cat([T, torch.ones_like(T)], dim=1)
    try:
        # beta contains the coefficients for T and the intercept
        beta = torch.linalg.lstsq(X_reg, Y).solution
        Y_pred = torch.matmul(X_reg, beta)
        residuals = Y - Y_pred
    except torch.linalg.LinAlgError:
        # Fallback if lstsq fails (e.g., singular matrix)
        residuals = Y - Y.mean()

    # Now, calculate the squared covariance between s and the residuals
    residuals_mean = torch.mean(residuals)
    cov_sr = torch.mean((s - s_mean) * (residuals - residuals_mean))
    exogeneity_loss = cov_sr ** 2

    # --- 3. Combined Loss ---
    total_loss = relevance_loss + lambda_val * exogeneity_loss
    
    return total_loss, relevance_loss, exogeneity_loss