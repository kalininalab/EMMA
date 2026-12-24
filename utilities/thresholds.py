# threshold for Ki, Kd, IC50  and EC50
# https://pubchem.ncbi.nlm.nih.gov/bioassay/1795532#section=Description
EnInh_KiIcMic_nM = 1000
EnNi_KiECKdIC_nM = 10000
EnInh_inh_perc = 70
EnNi_inh_perc = 10
############
# threshold for Km
# https://bionumbers.hms.harvard.edu/bionumber.aspx?s=n&v=3&id=105085
# https://bionumbers.hms.harvard.edu/bionumber.aspx?s=n&v=1&id=111413
EnNi_km_nM = 100000000  # 0.1 M, 100 mM,100000 uM
EnSub_km_nM = 10000  # 10 uM


# Training hyperparameters, one entry per split method.
#
# initial_lr: everything that trains here (the two input projections, the encoder
#   layers and both heads) is randomly initialised -- the ESM2/MolFormer encoders are
#   frozen and precomputed -- so this is a from-scratch transformer. 1e-4 is the usual
#   range; the previous 1e-6 was roughly 100x too low to learn in the epoch budget.
# warmup_steps: EmmaEncoderLayer is post-norm (norm(x + sublayer(x))), which needs a
#   warmup ramp to stay stable at a realistic learning rate.
#
# Both classification tasks are near-perfectly balanced in EMMI_Dataset.pkl --
# Mainclass 95588/94847 and Subclass 47808/47039 -- so plain BCE is the default and
# the focal parameters below only apply when 16-1 is run with --loss focal.
_BASE_LOSS = {
    "reduction": "mean",
    "interaction_gamma": 3.0, "subclass_gamma": 2.0,
    "interaction_alpha": 0.5, "subclass_alpha": 0.5,
}

R_params = {
    "training": {"batch_size": 64, "initial_lr": 1e-4, "warmup_steps": 500,
                 "weight_decay": 4e-3, "max_epochs": 100},
    "loss": dict(_BASE_LOSS)
}

C1f_params = {
    "training": {"batch_size": 64, "initial_lr": 1e-4, "warmup_steps": 500,
                 "weight_decay": 4e-3, "max_epochs": 100},
    "loss": dict(_BASE_LOSS)
}

C1e_params = {
    "training": {"batch_size": 64, "initial_lr": 1e-4, "warmup_steps": 500,
                 "weight_decay": 4e-3, "max_epochs": 100},
    "loss": dict(_BASE_LOSS)
}

C1_params = {
    "training": {"batch_size": 64, "initial_lr": 1e-4, "warmup_steps": 500,
                 "weight_decay": 4e-3, "max_epochs": 100},
    "loss": dict(_BASE_LOSS)
}

I1e_params = {
    "training": {"batch_size": 64, "initial_lr": 1e-4, "warmup_steps": 500,
                 "weight_decay": 4e-3, "max_epochs": 100},
    "loss": dict(_BASE_LOSS)
}

I1f_params = {
    "training": {"batch_size": 64, "initial_lr": 1e-4, "warmup_steps": 500,
                 "weight_decay": 4e-3, "max_epochs": 100},
    "loss": dict(_BASE_LOSS)
}

C2_params = {
    "training": {"batch_size": 32, "initial_lr": 1e-4, "warmup_steps": 500,
                 "weight_decay": 8e-3, "max_epochs": 100},
    "loss": dict(_BASE_LOSS, interaction_alpha=0.3, subclass_alpha=0.3)
}



