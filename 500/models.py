import pymc as pm
import pandas as pd
import arviz as az
import numpy as np
import pytensor.tensor as pt
from scipy.stats import norm
from scipy.special import expit
import xarray as xr
from xarray import DataTree
from scipy.special import logit
from lifelines import KaplanMeierFitter
import matplotlib.pyplot as plt
def discrete_lognormal_logp(value, mu, sigma):
 
    value = pt.as_tensor_variable(value)
 
    # P(Y=0)=F(1)
    p0 = 0.5 * (
        1 + pt.erf((0 - mu) / (sigma * pt.sqrt(2)))
    )
 
    # P(Y=k), k>=1
    cdf_k = 0.5 * (
        1 + pt.erf(
            (pt.log(value) - mu) /
            (sigma * pt.sqrt(2))
        )
    )
 
    cdf_k1 = 0.5 * (
        1 + pt.erf(
            (pt.log(value + 1) - mu) /
            (sigma * pt.sqrt(2))
        )
    )
 
    pk = cdf_k1 - cdf_k
 
    prob = pt.switch(
        pt.eq(value, 0),
        p0,
        pk
    )
 
    return pt.log(prob + 1e-30)
def discrete_lognormal_mixture_logp(value,w,mu1,sigma1,mu2,sigma2):

    value = pt.as_tensor_variable(value)

    # component 1
    logp1 = discrete_lognormal_logp(value, mu1, sigma1)

    # component 2
    logp2 = discrete_lognormal_logp(value, mu2, sigma2)

    return pm.math.logaddexp(
        pt.log(w) + logp1,
        pt.log(1 - w) + logp2
    )
class MCMC:
    def __init__(self, resolved_data: np.array, censored_data: np.array):
        self.resolved_data = resolved_data+1e-10
        self.censored_data = censored_data+1e-10
   
 
    @staticmethod
    def log_survival_pt(x, param):
        q, b = param
        return ((x)**b)*pt.log(q)
   
    @staticmethod
    def log_survival_np(x, param):
        q, b = param
        return ((x)**b)*np.log(q)
   
    @classmethod
    def pmf(cls, x, param):
        return np.maximum(np.exp(cls.log_survival_np(x, param))-np.exp(cls.log_survival_np(x+1, param)), 0)
   
    @classmethod
    def loo(cls, resolved_data, censored_data, trace, param_names:list[str]):
        t = np.asarray(resolved_data, dtype=np.int64)
        c = np.asarray(censored_data, dtype=np.int64)

        param = [np.asarray(trace.posterior[f"{var}"].values, dtype=np.float64)[:, :, None] for var in param_names]
        for var in param_names:
            print(f'{var}', np.asarray(trace.posterior[f"{var}"].shape))
        # resolved_loglik should be the log of the pmf on the resolved samples
        resolved_probs = cls.pmf(t[None, None, :], param)
        resolved_loglik = np.log(resolved_probs)
        # resolved_loglik = np.log(
        #     np.maximum(
        #         resolved_probs,
        #         1e-300
        #     )
        # )
 
        print('resolved_loglik:', resolved_loglik.shape)
 
        # censored_loglik should be the log of the survival function on the right-censored samples
        censored_loglik = cls.log_survival_np(c[None, None, :], param)
        print('censored_loglik:', censored_loglik.shape)
       
        log_likelihood = np.concatenate(
            [resolved_loglik, censored_loglik],
            axis=-1
        )
        print('total_loglik before mask:', log_likelihood.shape)
 
       
        mask = np.std(
            log_likelihood.reshape(-1, log_likelihood.shape[-1]),
            axis=0
        ) > 1e-12
 
        log_likelihood = log_likelihood[..., mask]
        print('total_loglik after mask:', log_likelihood.shape)
 
 
        posterior_ds = trace["posterior"].ds
 
        loglik_ds = xr.Dataset(
            {
                "all_obs": (
                    ("chain", "draw", "obs"),
                    log_likelihood
                )
            }
        )
       
        loo_tree = DataTree(
            children={
                "posterior": DataTree(dataset=posterior_ds),
                "log_likelihood": DataTree(dataset=loglik_ds)
            }
        )
        return az.loo(loo_tree, var_name='all_obs')
    
    def HazardFunction(self, years):
        rsl =[]
        for k in range(years):
            p_k = self.result[k]/(1-np.sum(self.result[:k]))
            if p_k==0:
                # print(k)
                p_k = np.mean(rsl[max(k-3,0):k])
            rsl.append(p_k)
        return rsl
    
    def Inference(self, plot:str):
        if plot == 'trace':
            az.plot_trace(self.trace)
        if plot == 'auto':
            az.plot_autocorr(self.trace)
        if plot == 'converge':
            print(az.rhat(self.trace))
        if plot == 'effective':
            print(az.ess(self.trace))
        if plot == 'summary':
            az.summary(self.trace)
        else:
            print("No associated plots")
    
    def CensoredVisual(self, title:str, data, mc_apl, mc_haz):
        full_kmf = KaplanMeierFitter()
        full_kmf.fit(data['year_span'], event_observed=data['resolved'])
        full_g_survival = pd.Series(full_kmf.survival_function_["KM_estimate"])
        full_survival = full_g_survival.shift(1, fill_value=1)
        full_empirical_pmf = full_survival-full_survival.shift(-1, fill_value=0)
        full_hazard = full_empirical_pmf/full_survival
        # full_logit = logit(full_hazard)
        m = len(mc_apl)
        x, y, z = np.arange(m), mc_apl, mc_haz
        plt.figure(figsize=(15,5))
        plt.subplot(1,2,1)
        plt.plot(mc_apl)
        plt.scatter(x,y, label='apl')

        for xi, yi in zip(x, y):
            plt.text(xi, yi, f"{yi:.2f}", fontsize=9)
        plt.plot(full_empirical_pmf, label='emp')
        plt.title(f"{title}")
        plt.legend()

        plt.subplot(1,2,2)
        plt.plot(mc_haz)
        plt.scatter(x,z, label='haz')
        for xi, zi in zip(x, z):
            plt.text(xi, zi, f"{zi:.2f}", fontsize=9)
        plt.plot(full_hazard, label='emp')
        plt.title(f"{title}")
        plt.legend()
        plt.show()

class BetaExpWeibull(MCMC):
    def __init__(self, resolved_data: np.array, censored_data: np.array):
         super().__init__(resolved_data, censored_data)
    
    @staticmethod
    def log_survival_pt(x, param):
        q, b = param
        return ((x)**b)*pt.log(q)
   
    @staticmethod
    def log_survival_np(x, param):
        q, b = param
        return ((x)**b)*np.log(q)
    
    def PosteriorSampling(self, alpha_lam1, alpha_lam2, beta_lam, sample_size=int(5e4), burn_in=1000):
        with pm.Model() as model:
            q = pm.Beta("q", alpha=alpha_lam1, beta=alpha_lam2)
            beta  = pm.Exponential("beta", lam=beta_lam)

            # Likelihood: Weibull
            # PyMC parameterizes Geometric with p = success probability
            obs = pm.DiscreteWeibull("obs", q=q, beta=beta, observed=self.resolved_data)
            
            y_new = pm.DiscreteWeibull(
                    "y_new",
                    q=q,
                    beta=beta,
                )
            survival_probs = self.log_survival_pt((pt.as_tensor(self.censored_data)), [q, beta])
            censored_probs = pm.Potential('censored', survival_probs.sum())
            # NUTS sampler

            trace = pm.sample(
                draws=sample_size,
                tune=burn_in,
                target_accept=0.90,
                return_inferencedata=True,
            )
            pm.compute_log_likelihood(trace, model=model)
        self.trace = trace
        self.model = model
        self.param_names=['q', 'beta']
        self.posterior_samples=np.column_stack([trace.posterior[param].values.flatten() for param in self.param_names])
        print(f"Score:{self.loo(self.resolved_data, self.censored_data, self.trace, param_names=self.param_names)}")
        print(f'Average Acceptance Rate: {trace.sample_stats["acceptance_rate"].mean().values}')
        print(f'Top 5 Samples:{self.posterior_samples[45:50]}') 
        
        q_samples = self.posterior_samples[:, 0]
        beta_samples = self.posterior_samples[:, 1]

        mean_q = np.mean(q_samples)
        var_q = np.var(q_samples)

        mean_beta = np.mean(beta_samples)

        return mean_q,  var_q, mean_beta
        
        # m = len(self.posterior_samples)
        #Method 1
        #Calculate the average of marginal distribution given posterior samples across year=0,1,...,15
        # self.cond_prop = pm.sample_posterior_predictive(x=np.arange(self.years)[None, :], q=self.posterior_samples[:, 0], beta=self.posterior_samples[:, 1])
        # self.result_1 = np.mean(self.cond_prop, axis=0)
        #Method 2
        # with model:
        #     self.ppc = pm.sample_posterior_predictive(self.trace, var_names=['y_new'])
        # values = self.ppc.posterior_predictive['y_new'].values.reshape(-1)
        # self.result = np.bincount(values)/len(values)
        
        # print(f"Score:{az.loo(trace)}")
        # # self.result = (self.result_1+ self.result_2[:self.years])/2
        # return self.result

    def AppealSampling(self, m):
        def weibull_dist(x, q, beta):
            
            return q ** (x**beta) - q ** ((x + 1)**beta)

        # with self.model:
        #     self.ppc = pm.sample_posterior_predictive(self.trace, var_names=['y_new'])
        #     values = self.ppc.posterior_predictive['y_new'].values.reshape(-1)
        #     self.result = np.bincount(values)/len(values)
        self.cond_prop = weibull_dist(x=np.arange(m+1)[:, None], q=self.posterior_samples[:,0][None, :], beta=self.posterior_samples[:,1][None, :])
        self.result = np.mean(self.cond_prop, axis=1)
        # self.result = (self.result_1+ self.result_2[:self.years])/2
        return self.result

class BetaGeom(MCMC):
    def __init__(self, resolved_data: np.array, censored_data: np.array):
         super().__init__(resolved_data, censored_data)

    def PosteriorSampling(self, alpha, beta, sample_size=int(1e5), burn_in=1000):
        
        with pm.Model() as model:
            lam = pm.Beta("lam", alpha=alpha, beta=beta)

            # Likelihood: Geometric
            # PyMC parameterizes Geometric with p = success probability
            obs = pm.Geometric("obs", p=lam, observed=self.data)

            # Metropolis sampler
            # step = pm.Metropolis(
            #     S=np.array([0.05]), #Proposal Size 
            # )

            trace = pm.sample(
                draws=sample_size,
                tune=burn_in,
                return_inferencedata=True,
                initvals={"lam": 0.5}
            )
            pm.compute_log_likelihood(trace, model=model)
        self.trace = trace
        self.posterior_samples=trace.posterior['lam'].values.flatten()#Put the output here, it should by np.array
        print(f'Average Acceptance Rate: {trace.sample_stats["acceptance_rate"].mean().values}')
        print(f'Top 10 Samples:{self.posterior_samples[:10]}')

    def AppealSampling(self):

        #Use posterior samples to get the appeal samples

        m = len(self.posterior_samples)
        self.years = 10
        from scipy.stats import weibull_min, geom
        #Method 1
        #Calculate the average of marginal distribution given posterior samples across year=0,1,...,15
        self.cond_prop = geom.pmf(k=np.arange(self.years+1)[None, :], p=self.posterior_samples[:, None])
        self.result_1 = np.mean(self.cond_prop, axis=0)
        '''
        ie.
        cond_prop = poisson.pmf(k=np.arange(15)[None, :], mu=posterior[:, None])
        '''
        #Method 2
        self.appeal_counts = np.random.geometric(p=self.posterior_samples)
        self.result_2 = np.bincount(self.appeal_counts)/m
        '''
        ie.
        self.appeal_counts = np.random.poisson(lam=self.posterior_samples)
        '''
        print(f"Score:{az.loo(self.trace)}")
        self.result = (self.result_1+ self.result_2[:self.years+1])/2
        self.result = self.result[1:]
        return self.result

class BetaGammaWeibull(MCMC):
    def __init__(self, resolved_data: np.array, censored_data: np.array):
         super().__init__(resolved_data, censored_data)
    @staticmethod
    def log_survival_pt(x, param):
        q, b = param
        return ((x)**b)*pt.log(q)
   
    @staticmethod
    def log_survival_np(x, param):
        q, b = param
        return ((x)**b)*np.log(q)
    
    def PosteriorSampling(self, alpha_lam1:float, alpha_lam2:float, beta_lam1:float, beta_lam2:float, sample_size=int(5e3), burn_in=1000):
        # print(alpha_lam1, alpha_lam2)
        # print(beta_lam1, beta_lam2)

        with pm.Model() as model:
            q = pm.Beta("q", alpha=alpha_lam1, beta=alpha_lam2)
            beta  = pm.Gamma("beta", alpha=beta_lam1, beta=beta_lam2)

            # Likelihood: Weibull
            # PyMC parameterizes Geometric with p = success probability
            obs = pm.DiscreteWeibull("obs", q=q, beta=beta, observed=self.resolved_data)

            survival_probs = self.log_survival_pt((pt.as_tensor(self.censored_data)), [q, beta])
            censored_probs = pm.Potential('censored', survival_probs.sum())
            # NUTS sampler
            # model.debug()
            trace = pm.sample(
                draws=sample_size,
                tune=burn_in,
                return_inferencedata=True,
                random_seed=1
            )
            
        pm.compute_log_likelihood(trace, model=model)
        with model:
            y_new = pm.DiscreteWeibull(
                "y_new",
                q=q,
                beta=beta,
            )

        self.trace = trace
        self.model = model
        self.param_names =  ['q', 'beta']
        self.posterior_samples=np.column_stack([trace.posterior[param].values.flatten() for param in self.param_names])
        print(f"Score:{self.loo(self.resolved_data, self.censored_data, self.trace, param_names=self.param_names)}")
        print(f'Average Acceptance Rate: {trace.sample_stats["acceptance_rate"].mean().values}')
        print(f'Top 5 Samples:{self.posterior_samples[45:50]}') 
        
        # q_samples = self.posterior_samples[:, 0]
        # beta_samples = self.posterior_samples[:, 1]

        # mean_q = np.mean(q_samples)
        # var_q = np.var(q_samples)

        # mean_beta = np.mean(beta_samples)
        # var_beta=np.var(beta_samples)
        # return mean_q,  var_q, mean_beta, var_beta
    def AppealSampling(self, m):
        def weibull_dist(x, q, beta):
            
            return q ** (x**beta) - q ** ((x + 1)**beta)

        # with self.model:
        #     self.ppc = pm.sample_posterior_predictive(self.trace, var_names=['y_new'])
        #     values = self.ppc.posterior_predictive['y_new'].values.reshape(-1)
        #     self.result = np.bincount(values)/len(values)
        self.cond_prop = weibull_dist(x=np.arange(m+1)[:, None], q=self.posterior_samples[:,0][None, :], beta=self.posterior_samples[:,1][None, :])
        self.result = np.mean(self.cond_prop, axis=1)
        # self.result = (self.result_1+ self.result_2[:self.years])/2
        return self.result

class NormalHalfLogNormal(MCMC):
    def __init__(self, resolved_data: np.array, censored_data: np.array):
         super().__init__(resolved_data, censored_data)

    @staticmethod
    def log_survival_np(x, param):
        mu, sigma = param
        return norm.logsf(
            np.log(x),
            loc=mu,
            scale=sigma
        )
 
   
    @staticmethod
    def log_survival_pt(x, param):
        mu, sigma = param
        safe_x = pt.switch(
            pt.eq(x, 0),
            1,
            x
        )
 
        logS = pt.log(
            1 - 0.5 * (
                1 + pt.erf(
                    (pt.log(safe_x) - mu) /
                    (sigma * pt.sqrt(2))
                )
            )
        )
 
        return pt.switch(
            pt.eq(x, 0),
            0.0,
            logS
        )  
    
    def PosteriorSampling(self, hyper: dict, sample_size=5000, burn_in=1000):
 
        with pm.Model() as model:
 
            mu = pm.Normal(
                "mu",
                mu=hyper["n_mu"],
                sigma=hyper["n_sigma"]
            )
 
            sigma = pm.HalfNormal(
                "sigma",
                sigma=hyper["hn_sigma"]
            )
 
 
            Y_obs = pm.CustomDist(
                "y",
                mu,
                sigma,
                logp=discrete_lognormal_logp,
                observed=self.resolved_data
            )

            trace = pm.sample(
                draws=sample_size,
                tune=burn_in,
                return_inferencedata=True
            )
            survival_probs = self.log_survival_pt((pt.as_tensor(self.censored_data)), [mu, sigma])
            censored_probs = pm.Potential('censored', survival_probs.sum())
        pm.compute_log_likelihood(trace, model=model)
 
        self.model = model
        self.trace = trace
 
        self.param_names=['mu', 'sigma']
        self.posterior_samples=np.column_stack([trace.posterior[param].values.flatten() for param in self.param_names])
        print(f"Score:{self.loo(self.resolved_data, self.censored_data, self.trace, param_names=self.param_names)}")
        print(f'Average Acceptance Rate: {trace.sample_stats["acceptance_rate"].mean().values}')
        print(f'Top 10 Samples:{self.posterior_samples[:10]}')

    def AppealSampling(self, max_k):
        # ---------- Method 1 ----------
        mu_samples = self.posterior_samples[:, 0]
        sigma_samples = self.posterior_samples[:, 1]
 
        # max_k = max(np.concatenate([self.resolved_data, self.censored_data]))+1
 
        # simulated = []
 
        # for mu, sigma in zip(mu_samples, sigma_samples):
 
        #     k = np.arange(max_k + 1)
 
        #     probs = np.empty(max_k + 1)
 
        #     probs[0] = norm.cdf((0 - mu) / sigma)
 
        #     probs[1:] = (
        #         norm.cdf((np.log(k[1:] + 1) - mu) / sigma)
        #         - norm.cdf((np.log(k[1:]) - mu) / sigma)
        #     )
 
        #     probs = probs / probs.sum()
 
        #     simulated.append(
        #         np.random.choice(k, p=probs)
        #     )
 
        # simulated = np.asarray(simulated)
 
        # self.result_1 = (
        #     np.bincount(simulated) /
        #     len(simulated)
        # )
 
        # ---------- Method 2 ----------
        K = np.arange(max_k+1)
 
        probs = np.empty(
            (len(mu_samples), len(K))
        )
 
        probs[:, 0] = norm.cdf(
            (-mu_samples) / sigma_samples
        )
 
        if len(K) > 1:
 
            probs[:, 1:] = (
                norm.cdf(
                    (np.log(K[1:] + 1)[None, :] - mu_samples[:, None])
                    / sigma_samples[:, None]
                )
                -
                norm.cdf(
                    (np.log(K[1:])[None, :] - mu_samples[:, None])
                    / sigma_samples[:, None]
                )
            )
 
        self.result = probs.mean(axis=0)
        # self.result=self.result_1
        # self.result = (self.result_1+self.result_2)/2
 
        return self.result
    
class MixLog(MCMC):
    def __init__(self, resolved_data: np.array, censored_data: np.array):
         super().__init__(resolved_data, censored_data)

    @staticmethod
    def log_survival_np(x, param):
        
        w, mu1, sigma1, mu2, sigma2 = param

        s1 = norm.sf((np.log(x) - mu1) / sigma1)
        s2 = norm.sf((np.log(x) - mu2) / sigma2)

        return np.log(w * s1 + (1 - w) * s2)


    @staticmethod
    def log_survival_pt(x, param):
        w, mu1, sigma1, mu2, sigma2 = param
        safe_x = pt.switch(
            pt.eq(x, 0),
            1,
            x
        )
    
        s1 = 1 - 0.5 * (
            1 + pt.erf(
                (pt.log(safe_x) - mu1) /
                (sigma1 * pt.sqrt(2))
            )
        )
        s2 = 1 - 0.5 * (
            1 + pt.erf(
                (pt.log(safe_x) - mu2) /
                (sigma2 * pt.sqrt(2))
            )
        )
    
        return pt.switch(
            pt.eq(x, 0),
            0.0,
            pt.log(w*s1 + (1-w)*s2)
        )  

    def PosteriorSampling(self, w_hyper:dict, hyper1: dict, hyper2: dict, sample_size=5000, burn_in=1000):
        with pm.Model() as model:

            w = pm.Beta("w", alpha=w_hyper['alpha'], beta=w_hyper['beta'])

            mu1 = pm.Normal(
                "mu1",
                mu=hyper1["n_mu"],
                sigma=hyper1["n_sigma"]
            )

            sigma1 = pm.HalfNormal(
                "sigma1",
                sigma=hyper1["hn_sigma"]
            )

            mu2 = pm.Normal(
                "mu2",
                mu=hyper2["n_mu"],
                sigma=hyper2["n_sigma"]
            )

            sigma2 = pm.HalfNormal(
                "sigma2",
                sigma=hyper2["hn_sigma"]
            )

            obs = pm.CustomDist(
                "obs",
                w,
                mu1,
                sigma1,
                mu2,
                sigma2,
                logp=discrete_lognormal_mixture_logp,
                observed=self.resolved_data,
                target_accept = 0.99
            )
            survival_probs = self.log_survival_pt((pt.as_tensor(self.censored_data)), [w, mu1, sigma1, mu2, sigma2])
            censored_probs = pm.Potential('censored', survival_probs.sum())
            trace = pm.sample(
                draws=sample_size,
                tune=burn_in,
                return_inferencedata=True
            )
        pm.compute_log_likelihood(trace, model=model)
        self.model = model
        self.trace = trace
        self.param_names=['w', 'mu1', 'mu2', 'sigma1', 'sigma2']
        self.posterior_samples=np.column_stack([trace.posterior[param].values.flatten() for param in self.param_names])
        print(f"Score:{self.loo(self.resolved_data, self.censored_data, self.trace, param_names=self.param_names)}")
        print(f'Average Acceptance Rate: {trace.sample_stats["acceptance_rate"].mean().values}')
        print(f'Random Samples:{self.posterior_samples[67]}')

    def AppealSampling(self):
        w, mu1, mu2, sigma1, sigma2 = self.posterior_samples.T

        N = len(w)

        y_new = np.empty(N, dtype=int)

        for i in range(N):

            u = np.random.rand()

            if u < w[i]:
                x = np.random.lognormal(mu1[i], sigma1[i])
            else:
                x = np.random.lognormal(mu2[i], sigma2[i])

            y_new[i] = int(np.floor(x))

        
        self.result = np.bincount(y_new)
        self.result = self.result / self.result.sum()


        return self.result
    
class HazardMCMC(MCMC):
    def __init__(self, resolved_data: np.array, censored_data:np.array):
        super().__init__(resolved_data, censored_data)
    @staticmethod
    def log_survival_np(x, params):
        intercept, slope = params
        if x.size == 0:
            return np.empty((*intercept.shape[:-1], 0))
        x = np.asarray(x).astype(int)
        x = x.reshape(1, -1)
        max_needed = np.max(x)
 
        # Shape:
        # intercept (..., 1)
        # slope     (..., 1)
        # timeline  (K,)
        timeline = np.arange(max_needed+1)
 
        # h shape (..., K)
        h = expit(intercept + slope * timeline)
 
        # S(t)
        # shape (..., K+1)
        survival = np.concatenate(
            [
                np.ones(h.shape[:-1] + (1,)),
                np.cumprod(1 - h, axis=-1)
            ],
            axis=-1
        )
 
        # Gather survival at requested times
        #
        # Example:
        # survival (20000, 16)
        # x        (1, 15)
        #
        # result   (20000, 15)
        #
 
        print("survival:", survival.shape)
        print("x:", x.shape)
        # print(x.squeeze())
        result = survival[..., x.ravel()]
        print('result:', result.shape)
        return np.log(np.maximum(result, 1e-300))
 
   
    @staticmethod
    def log_survival_pt(x, params):
        x=pt.cast(x, 'int64')
        intercept, slope = params
       
        max_needed = pt.max(pt.atleast_1d(x))
        h = pm.math.sigmoid(intercept + slope*pt.arange(max_needed + 1))
 
        survival = pt.concatenate([
            pt.ones((1,)),
            pt.cumprod(1 - h, axis=-1)
        ])
 
        return pt.log(
            pt.maximum(
                survival[x],
                1e-300
            )
        )
   
    @classmethod
    def log_pmf_pt(cls, x, params):
        log_S_t = cls.log_survival_pt(x, params)
        log_S_tp1 = cls.log_survival_pt(x + 1, params)
 
        return pm.math.logdiffexp(log_S_t, log_S_tp1)
 
 
   
    def PosteriorSampling(self, max_k, hyper:dict, sample_size=5000, burn_in=1000):
        self.max_k = max_k+1
        print(self.max_k)
        with pm.Model() as model:
 
            intercept = pm.Normal('intercept', mu=hyper['n_mu'], sigma=hyper['n_sigma'])
            slope = pm.HalfNormal('slope', sigma=hyper['hn_sigma'])
            params = pt.stack([intercept, slope])
            y = pm.CustomDist(
                'y',
                params,
                observed=self.resolved_data,
                logp=self.log_pmf_pt
            )
            if len(self.censored_data) > 0:
                censored_probs = pm.Potential('censored', self.log_survival_pt(self.censored_data, (intercept, slope)).sum())
 
            trace = pm.sample(
                draws=sample_size,
                target_accept=0.95,
                tune=burn_in,
                return_inferencedata=True
            )
 
        timeline = pt.arange(self.max_k)
 
        log_p = self.log_pmf_pt(timeline, (intercept, slope))
 
        pmf = pt.exp(log_p)
        with model:
            y_new = pm.Categorical(
                "y_new",
                p=pmf
            )
 
        self.model = model
        self.trace = trace
        self.param_names=['intercept', 'slope']
        self.posterior_samples = np.column_stack([trace.posterior[param].values.flatten() for param in self.param_names])
        print(f"Score:{self.loo(self.resolved_data, self.censored_data, self.trace, param_names=self.param_names)}")
        print(f'Average Acceptance Rate: {trace.sample_stats["acceptance_rate"].mean().values}')
        print(f'Random Samples:{self.posterior_samples[67]}')
 
 
    def AppealSampling(self, max_k):
        self.max_k = max_k
        # Method 1: get frequency of posterior predictive model
        # with self.model:
        #     self.ppc = pm.sample_posterior_predictive(self.trace, var_names=['y_new'])
        #     values = self.ppc.posterior_predictive['y_new'].values.reshape(-1)
        #     self.result_1 = np.bincount(values)/len(values)
 
        # Method 2: average of raw probabilities of posterior predictive model
        intercept = self.posterior_samples[:, 0][..., None]
        slope = self.posterior_samples[:, 1][..., None]
        # randoms = self.posterior_samples[:, 3:]
        print(intercept.shape)
        print(slope.shape)
        k = np.arange(self.max_k)[None, :]
        print(k.shape)
        probs = self.pmf(k, (intercept, slope))
        self.survival = 1 - np.cumsum(probs, axis=1) + probs
        self.hazards = probs / np.maximum(self.survival, 1e-300)
        print(probs)
        self.result = probs.mean(axis=0)
        return self.result