import numpy as np
from scipy import optimize

# do NOT change the next three lines
np.random.seed(123456)  # set seed
# simulate 30 IID samples drawn from Normal(10,2) RV
normallySimulatedDataSamples = np.random.normal(10, 2, 30)

# define the negative log likelihood function you want to minimize by editing XXX
def negLogLklOfIIDNormalSamples(parameters):
    '''return the -log(likelihood) of normallySimulatedDataSamples with mean and variance parameters'''
    mu_param = parameters[0]   # mean
    sigma_param = parameters[1]   # standard deviation
    n = len(normallySimulatedDataSamples)
    
    # Log-likelihood calculation (variance is sigma_param**2)
    log_lkhd = -0.5 * n * np.log(2 * np.pi * sigma_param**2) \
               - (1 / (2 * sigma_param**2)) * np.sum((normallySimulatedDataSamples - mu_param) ** 2)
    
    return -log_lkhd  # return negative log-likelihood

# specify the constraints for each parameter
parameter_bounding_box = ((-20, 20), (0.1, 5))  # constraints for mean and standard deviation
initial_arguments = np.array([10, 2])  # starting values for the optimization

# Minimize the negative log-likelihood
result_problem2_opt = optimize.minimize(negLogLklOfIIDNormalSamples, initial_arguments, 
                                        bounds=parameter_bounding_box, method='L-BFGS-B')
result_problem2_opt
