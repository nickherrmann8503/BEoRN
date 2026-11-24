"""
Black Hole Evolution and Emission
"""
import logging
logger = logging.getLogger(__name__)

#General imports
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad,cumulative_trapezoid,trapezoid
import matplotlib.pyplot as plt
from time import time
from random import random

#seed random
rng = np.random.default_rng(seed=0)

#beorn
from ..cosmo import Hubble #Hubble parameter [yr-1]
from ..astro import f_star_Halo
from ..structs.parameters import Parameters
from ..constants import h_eV_sec, eV_per_erg,h__,Hz_per_eV
from .massaccretion import mass_accretion

#merger trees
import toolscosmo
from toolscosmo import _merger_trees,merger_trees


#constants to add
A = 2*1e-8

#Cosmological functions
def dtdz(z,parameters):
    return 1/((1+z)*Hubble(z,parameters))
def dzdt(z,parameters):
    return (1+z)*Hubble(z,parameters)

def z_to_t(zs,parameters):
    if not isinstance(zs,np.ndarray):
        return -quad(dtdz, zs,np.inf,args=(parameters))[0]
    return np.array([-quad(dtdz, z,np.inf)[0] for z in zs])

def t_to_z(ts,parameters):
    if not isinstance(ts,np.ndarray):
        return brentq(lambda z: z_to_t(z,parameters)-ts, -1, 3000)
    return np.array([brentq(lambda z: z_to_t(z,parameters)-t, -1, 3000) for t in ts])

def cosmic_time(z, parameters):
    """Age of the universe at redshift z in yr (flat LCDM, no radiation). Works on arrays."""
    Om = parameters.cosmology.Om
    OL = parameters.cosmology.Ol
    H0_yr = 100.0*parameters.cosmology.h0 / 977.8e9          # km/s/Mpc -> 1/yr
    return 2 / (3 * H0_yr * np.sqrt(OL)) * np.arcsinh(np.sqrt(OL / Om) * (1 + z)**-1.5)


#Seeding mechanism
def stellar_seed_mass_eq(z,M0,M_seed,parameters):
    #TODO 
    """Compute difference between total stellar mass and black hole seed mass
    
    Args:
        z (np.ndarray/float): redshift at which to evaluate difference
        M0 (float): descendant halo mass
        M_seed (float): Black hole seed mass

    Returns:
        (np.ndarray/float)
    """
    z0 = 5
    zs = np.linspace(z0,z,100)
    mval = mass_accretion(parameters,zs,np.array([M0]),np.array([0.785]))[0]
    fval = (f_star_Halo(parameters,mval).squeeze())[-1]
    Ob,Om = parameters.cosmology.Ob,parameters.cosmology.Om
    return Ob/Om*fval*mval.squeeze()[-1]-M_seed

def duty_cycle(M_BH,f0,gamma):
    #Compute the duty cycle of black hole accretion as a function of black hole mass.
    #TODO still constant, find appropriate values for f0 and gamma
    return f0
    #return f0/(1+(1e6/M_BH)**gamma)

def z_seed(M0,M_seed,parameters):
    funct = lambda z: stellar_seed_mass_eq(z,M0,M_seed,parameters)
    try:
        z_seed_solution = brentq(funct, 4, 32)
    except:
        return 5
    return z_seed_solution

def dN_dzdxi(Mh,xi,z):
    #Compute the number of mergers per unit redshift and per unit progenitor mass
    #TODO put these constants in Parameters
    alpha,beta,gamma,eta = 0.133,-1.995,0.263,0.0993
    A_,xi_ = 0.0104,9.72e-3
    
    return A_*(Mh/1e12)**alpha*(xi)**beta*np.exp((xi/xi_)**gamma)*(1+z)**eta #fakhouri 2010
    #return A_*(Mh/1e12)**alpha*(Mp/Mh)**beta*np.exp((Mp/(Mh*xi_))**gamma)*(1+z)**eta #fakhouri 2010
    


def p_merge(Mh,Mp,xi,p):
    """Model Black hole mergers
    
    Args:
        Mh (float): descendant halo mass
        Mp (float): progenitor descendant halo mass
        xi (float): ratio of masses above which the black holes can merge
        p (float): probability of black holes to merge given their halos merge

    Returns:
        (float)
    """
    if Mp/Mh >xi:
        return p
    else:
        return 0.0

def get_scattered_parameters(parameters,N):

    f0s = rng.normal(parameters.source.f0,parameters.source.f0_sig,N)
    f0s = np.maximum(f0s,0)
    Mseeds = rng.normal(parameters.source.M_seed,parameters.source.M_seed_sig,N)
    Mseeds = np.maximum(Mseeds,0)
    ps = rng.normal(parameters.source.p_merge,parameters.source.p_merge_sig,N)
    ps = np.maximum(ps,0)
    xis = rng.normal(parameters.source.xi,parameters.source.xi_sig,N)
    xis = np.maximum(xis,0)

    return f0s,Mseeds,ps,xis



"""def black_hole_mass_iterative(zn,Mh0,parameters):
    Compute the black hole mass evolution for different halo mass and redshift bins
    
    Args:
        zn (np.ndarray): redshift bins
        Mh0 (np.ndarray): descendent halo masses

    Returns:
        numpy.ndarray: Black Hole mass growth in redshift and descendant halo mass bins
        shape (len(Mh0),len(zn))

    #parameters
    Mseed = parameters.source.M_seed
    f0 = parameters.source.f0
    p = parameters.source.p_merge
    xi = parameters.source.xi

    Mh = np.sort(Mh0)
    Mh = Mh[::-1]

    #solve seeding equation for every halo
    z_seeds = np.array([z_seed(m,Mseed,parameters) for m in Mh])
    Dz = np.abs(zn[1]-zn[0])
    
    #initiate array
    M_BH = np.zeros((len(Mh),len(zn)))
    M_BH_dot = np.zeros((len(Mh),len(zn)))
    #print(z_seeds)
    #seeding 
    for i,zseed in enumerate(z_seeds):
        index = np.digitize(zseed,zn)
        if index != len(zn):
            M_BH[i][index] = Mseed
    
    #loop through z bins
    for n in range(1,len(zn)):
        #loop through M bins
        for l in range(len(Mh)-1,-1,-1):

            M_BH[l][n] += M_BH[l][n-1]

            #eddington accretion from the previous z bin
            gas_accr = A*duty_cycle(M_BH[l][n-1],f0,0)*M_BH[l][n-1]*dtdz(zn[n],parameters)

            #mergers from smaller mass halos
            mergers = 0.0
            for i in range(len(Mh)-1,l,-1):
                
                mergers +=  np.abs((Mh[i]-Mh[i-1]))/Mh[l]*dN_dzdMp(Mh[l],Mh[i],zn[n]) * M_BH[i][n] * p_merge(Mh[l],Mh[i],xi,p)
            
            #add both contributions
            delta_M = gas_accr+ mergers
            
            #add them times the redshift step
            M_BH[l][n] += delta_M * Dz

            #save change
            M_BH_dot[l][n] += delta_M * dzdt(zn[n],parameters)

    return M_BH,M_BH_dot,Mh"""

def black_hole_mass_iterative(zn,Mh0,parameters):
    #NOW WITH SCATTER and hopefully faster
    """Compute the black hole mass evolution for different halo mass and redshift bins
    
    Args:
        zn (np.ndarray): redshift bins
        Mh0 (np.ndarray): descendent halo masses

    Returns:
        numpy.ndarray: Black Hole mass growth in redshift and descendant halo mass bins
        shape (len(Mh0),len(zn))
    """
    #parameters
    Mseed = parameters.source.M_seed
    f0 = parameters.source.f0
    p = parameters.source.p_merge
    xi = parameters.source.xi
    if isinstance(Mh0,np.ndarray):
        f0s,Mseeds,ps,xis = get_scattered_parameters(parameters,Mh0.size)
    elif isinstance(Mh0,list):
        f0s,Mseeds,ps,xis = get_scattered_parameters(parameters,len(Mh0))
    else:
        f0s,Mseeds,ps,xis = get_scattered_parameters(parameters,1)
    #print(f0s,Mseeds,ps,xis)
    #print("mseeds:",Mseeds)
    Mh = np.sort(Mh0)
    Mh = Mh[::-1]
    #get this outside of the BH function once instead of every 
    halo_mass = mass_accretion(parameters,zn,Mh,np.array([0.5]))[0]

    #solve seeding equation for every halo
    
    z_seeds = np.array([z_seed(Mh[i],Mseeds[i],parameters) for i in range(len(Mh))])
    Dz = np.abs(zn[1]-zn[0])

    tn = cosmic_time(zn, parameters)
    #print("tn:",tn)

    #initiate array
    M_BH = np.zeros((len(Mh),len(zn)))
    #print(M_BH.dtype)
    M_BH_dot = np.zeros((len(Mh),len(zn)))
    M_mergers = np.zeros((len(Mh),len(zn)))
    M_h = np.zeros((len(Mh),len(zn)))
    M_h[:,0]= halo_mass[:,0,0]
    #print(halo_mass[0,0,0])
    #print(z_seeds)
    #seeding 
    
    """for i,zseed in enumerate(z_seeds):
        index = np.digitize(zseed,zn)
        if index != len(zn):
            #print(i,index)
            M_BH[i][index] = Mseeds[i]"""
    #similar seeding to dayal
    for i in range(len(Mh)):
        idx = np.argmax(halo_mass[i,0,:] > 1e5)
        M_BH[i,idx] = Mseeds[i]


    #loop = time()
    #print(M_BH)
    merged = np.full((len(Mh),len(Mh)),False)
    #loop through z bins
    for n in range(1,len(zn)):
        #loop through M bins
        M_BH[:,n] += M_BH[:,n-1]
        M_h[:,n] += M_h[:,n-1]

        #eddington accretion from the previous z bin
        #delta_M = A*duty_cycle(M_BH[:,n-1],f0s[:],0)*M_BH[:,n-1]*dtdz(zn[n],parameters)
        delta_M = M_BH[:,n-1] * (np.exp(A*duty_cycle(M_BH[:,n-1],f0s[:],0)*(tn[n]-tn[n-1])) - 1)
        mergers = np.zeros_like(delta_M)
        halo_mergers = np.zeros_like(delta_M)

        for l in range(len(Mh)-1,-1,-1):
            
            #mergers from smaller mass halos
            for i in range(len(Mh)-1,l,-1):
                if not merged[l][i]: #and random() < ps[l]:
                    #merger =  np.abs((Mh[i]-Mh[i-1]))/(Mh[l])*dN_dzdxi((Mh[l]+Mh[i]),Mh[i]/Mh[l],zn[n]) * M_BH[i][n] * p_merge(Mh[l],Mh[i],xis[l],ps[l])
                    #merger =  np.abs((Mh[i]-Mh[i-1]))/(Mh[l])*dN_dzdxi((Mh[l]),Mh[i]/Mh[l],zn[n]) * M_BH[i][n] * p_merge(Mh[l],Mh[i],xis[l],ps[l])                     
                    merger =  np.abs((halo_mass[i,0,n]-halo_mass[i-1,0,n]))/halo_mass[l,0,n]*dN_dzdxi(halo_mass[l,0,n]+halo_mass[i,0,n],halo_mass[i,0,n]/halo_mass[l,0,n],zn[n]) * M_BH[i][n] * p_merge(halo_mass[l,0,n],halo_mass[i,0,n],xis[l],ps[l])
                    
                    #halo_merger = np.abs((Mh[i]-Mh[i-1]))/Mh[l]*dN_dzdxi(Mh[l]+Mh[i],Mh[i]/Mh[l],zn[n]) * M_h[i][n]
                    halo_merger = np.abs((halo_mass[i,0,n]-halo_mass[i-1,0,n]))/halo_mass[l,0,n]*dN_dzdxi(halo_mass[l,0,n]+halo_mass[i,0,n],halo_mass[i,0,n]/halo_mass[l,0,n],zn[n]) * halo_mass[i,0,n]
                    #halo_merger = np.abs(M_h[i,n]-M_h[i-1,n])/M_h[l,n-1]*dN_dzdxi(M_h[l,n]+M_h[i,n],M_h[i,n]/M_h[l,n],zn[n]) * M_h[i,n]

                    halo_mergers[l] += halo_merger
                    delta_M[l] += merger * dzdt(zn[n],parameters) * (tn[n]-tn[n-1])
                    mergers[l] += merger * dzdt(zn[n],parameters) * (tn[n]-tn[n-1])
                    if merger > 0.0:
                        merged[l][i] = False
                
            #add them times the redshift step
            #M_BH[l,n] += delta_M[l] * (zn[n-1]-zn[n])
            M_BH[l,n] += delta_M[l] 
            #print(M_BH[l,n])
            #M_h[l,n] += halo_mergers[l]* (zn[n-1]-zn[n])
            M_h[l,n] += halo_mergers[l]
        """for l in range(len(Mh)-1,-1,-1):
                    
            #mergers from smaller mass halos
            for i in range(n-1,n-2,-1):
                if not merged[l][i]: #and random() < ps[l]:
                    #merger =  np.abs((Mh[i]-Mh[i-1]))/(Mh[l])*dN_dzdxi((Mh[l]+Mh[i]),Mh[i]/Mh[l],zn[n]) * M_BH[i][n] * p_merge(Mh[l],Mh[i],xis[l],ps[l])
                    #merger =  np.abs((Mh[i]-Mh[i-1]))/(Mh[l])*dN_dzdxi((Mh[l]),Mh[i]/Mh[l],zn[n]) * M_BH[i][n] * p_merge(Mh[l],Mh[i],xis[l],ps[l])                     
                    merger =  np.abs((halo_mass[l,0,i]-halo_mass[l,0,i-1]))/halo_mass[l,0,n]*dN_dzdxi(halo_mass[l,0,n]+halo_mass[l,0,i],halo_mass[l,0,i]/halo_mass[l,0,n],zn[n]) * M_BH[l][i] * p_merge(halo_mass[l,0,n],halo_mass[l,0,i],xis[l],ps[l])
                    
                    #halo_merger = np.abs((Mh[i]-Mh[i-1]))/Mh[l]*dN_dzdxi(Mh[l]+Mh[i],Mh[i]/Mh[l],zn[n]) * M_h[i][n]
                    #halo_merger = np.abs((halo_mass[i,0,n]-halo_mass[i-1,0,n]))/halo_mass[l,0,n]*dN_dzdxi(halo_mass[l,0,n]+halo_mass[i,0,n],halo_mass[i,0,n]/halo_mass[l,0,n],zn[n]) * halo_mass[i,0,n]
                    #halo_merger = np.abs(M_h[i,n]-M_h[i-1,n])/M_h[l,n-1]*dN_dzdxi(M_h[l,n]+M_h[i,n],M_h[i,n]/M_h[l,n],zn[n]) * M_h[i,n]

                    #halo_mergers[l] += halo_merger
                    delta_M[l] += merger
                    mergers[l] += merger
                    if merger > 0.0:
                        merged[l][i] = False
                
            #add them times the redshift step
            M_BH[l,n] += delta_M[l] * (zn[n-1]-zn[n])
            M_h[l,n] += halo_mergers[l]* (zn[n-1]-zn[n])"""
        M_BH_dot[:,n] += delta_M * dzdt(zn[n],parameters)
        M_mergers[:,n] += mergers * dzdt(zn[n],parameters)
    #print(time()-loop,"loop time")
    return M_BH,M_BH_dot,M_h
#original slow
"""def black_hole_mass_iterative(zn,Mh0,parameters):
    #NOW WITH SCATTER
    Compute the black hole mass evolution for different halo mass and redshift bins
    
    Args:
        zn (np.ndarray): redshift bins
        Mh0 (np.ndarray): descendent halo masses

    Returns:
        numpy.ndarray: Black Hole mass growth in redshift and descendant halo mass bins
        shape (len(Mh0),len(zn))
    
    #parameters
    Mseed = parameters.source.M_seed
    f0 = parameters.source.f0
    p = parameters.source.p_merge
    xi = parameters.source.xi
    if isinstance(Mh0,np.ndarray):
        f0s,Mseeds,ps,xis = get_scattered_parameters(parameters,Mh0.size)
    elif isinstance(Mh0,list):
        f0s,Mseeds,ps,xis = get_scattered_parameters(parameters,len(Mh0))
    else:
        f0s,Mseeds,ps,xis = get_scattered_parameters(parameters,1)
    

    Mh = np.sort(Mh0)
    Mh = Mh[::-1]

    #solve seeding equation for every halo
    z_seeds = np.array([z_seed(Mh[i],Mseeds[i],parameters) for i in range(len(Mh))])
    Dz = np.abs(zn[1]-zn[0])
    
    #initiate array
    M_BH = np.zeros((len(Mh),len(zn)))
    M_BH_dot = np.zeros((len(Mh),len(zn)))
    #print(z_seeds)
    #seeding 
    for i,zseed in enumerate(z_seeds):
        index = np.digitize(zseed,zn)
        if index != len(zn):
            M_BH[i][index] = Mseeds[i]
    
    #loop through z bins
    for n in range(1,len(zn)):
        #loop through M bins
        for l in range(len(Mh)-1,-1,-1):

            M_BH[l][n] += M_BH[l][n-1]

            #eddington accretion from the previous z bin
            gas_accr = A*duty_cycle(M_BH[l][n-1],f0s[l],0)*M_BH[l][n-1]*dtdz(zn[n],parameters)

            #mergers from smaller mass halos
            mergers = 0.0
            for i in range(len(Mh)-1,l,-1):
                
                mergers +=  np.abs((Mh[i]-Mh[i-1]))/Mh[l]*dN_dzdMp(Mh[l],Mh[i],zn[n]) * M_BH[i][n] * p_merge(Mh[l],Mh[i],xis[l],ps[l])
            
            #add both contributions
            delta_M = gas_accr+ mergers
            
            #add them times the redshift step
            M_BH[l][n] += delta_M * Dz

            #save change
            M_BH_dot[l][n] += delta_M * dzdt(zn[n],parameters)

    return M_BH,M_BH_dot,Mh
"""

def eps_xray_BH(nu_, parameters: Parameters,Mdot_BH,type):
    """Spectral distribution of X-ray emission per unit BH accretion.
    Args:
        nu_ (float or array): Photon frequency in Hz.
        parameters (Parameters): Model parameters container.

    Returns:
        float or array: Spectral photon emission rate per unit BH accretion.

    Notes:
        The implementation follows Eq. 15 and 16 of Felix's Thesis
    """
    #Hard coded parameters:
    k1 = -0.026
    k2 = 0.278
    c1 = 5.712
    c2 = 17.67
    beta = 0.24
    psi4375 = 0.73
    psi_min = 0.2
    psi_max = 0.84
    f_X = 1
    c_X = parameters.source.xray_normalisation #[erg/s yr/M_sun]
    e_r = 0.1 #radiative efficiency
    al_IMBH = 1.5 #spectral index for IMBH
    al_HMXB = 1.0 #spectral index for HMXB

    #calculate the obscured fraction of the AGN
    def obsc_fraction(L_X):
        return np.minimum(psi_max,np.maximum(psi_min,psi4375-beta*(np.log10(L_X)-43.75)))
    
    if type == "HMXB":
        sed_xray = al_HMXB
        norm_xray = (1 - sed_xray) / ((parameters.source.energy_max_sed_xray / h_eV_sec) ** (1 - sed_xray) - (parameters.source.energy_min_sed_xray / h_eV_sec) ** ( 1 - sed_xray)) ## [Hz**al-1]
        
        return parameters.source.xray_normalisation / parameters.cosmology.h0 * eV_per_erg * norm_xray * nu_ ** (-sed_xray) /(nu_*h_eV_sec)   # [photons/Hz/s/SFR]
            
        #normalize for each redshift
        Norm = 1.0/trapezoid(nu_**(-al_HMXB),nu_,axis=0)
        #print(A*f_X*c_X/(h_eV_sec*nu_) * nu_**(-al_HMXB) * eV_per_erg)
        return Norm*f_X*c_X/(h_eV_sec*nu_) * nu_**(-al_HMXB) * eV_per_erg #[photons/Hz/s /(yr/Msun)]
    elif type == "IMBH":
        L_bol = e_r*Mdot_BH*3e8**2
        K_X = np.full_like(L_bol,1.0)
        mask = L_bol > 0.0
        K_X[mask] = c1*(L_bol[mask]/1e10)**k1 + c2*(L_bol[mask]/1e10)**k2
        L_X = L_bol/K_X
        
        psi = obsc_fraction(L_X)
        #normalize for each redshift
        Norm = 1.0/trapezoid(nu_**(-al_IMBH),nu_,axis=0)
        #print((e_r*3e10**2)/(K_X * h_eV_sec/eV_per_erg * nu_) * (1-psi) * A * nu_**(-al_IMBH) * 6.3e25)
        return (e_r*3e10**2)/(K_X * h_eV_sec/eV_per_erg * nu_) * (1-psi) * Norm * nu_**(-al_IMBH) * 6.3e25



#MERGER TREES
def Theta_Orbit():
    #samples lognormal 
    log10 = norm(loc=-0.14,scale=0.26).rvs(random_state=rng)
    return 10**log10

def dynamical_time(z,parameters):
    return 0.1 * np.pi /Hubble(z,parameters) #in years

def merging_time(z,M_host,M_sat,parameters):
    return Theta_Orbit() * dynamical_time(z,parameters) * M_host/M_sat * 0.3722 /np.log(M_host/M_sat)

def cosmic_time(z, parameters):
    """Age of the universe at redshift z in yr (flat LCDM, no radiation). Works on arrays."""
    Om = parameters.cosmology.Om
    OL = parameters.cosmology.Ol
    H0_yr = 100.0*parameters.cosmology.h0 / 977.8e9          # km/s/Mpc -> 1/yr
    return 2 / (3 * H0_yr * np.sqrt(OL)) * np.arcsinh(np.sqrt(OL / Om) * (1 + z)**-1.5)


def get_merger_trees(descendant_halo_masses,redshifts):
    #redshifts in descending order
    trees = []
    for mass in descendant_halo_masses:
        Mtree_sim = merger_trees.MergerTree(mass,redshifts[-1],redshifts[0],mass*1e-7)
        #Mtree_sim = _merger_trees.ParkinsonColeHelly2008(param,mass,redshifts[-1],redshifts[0],mass*1e-6)
        Mtree_sim.run(verbose=False)
        trees.append(Mtree_sim)
    return np.array(trees)

def plot_trees(trees,descendant_halo_masses,redshifts):
    fig,ax = plt.subplots(figsize=(10, 7))
    Mh,Mhdot = mass_accretion(parameters,zn,descendant_halo_masses,np.array([0.5]))

    for i in range(len(descendant_halo_masses)):
        ax.plot(trees[i].main_branch_history['redshift'], trees[i].main_branch_history['mass_msun'], lw=2.5, label=f'Main Progenitor ({descendant_halo_masses[i]:.2e})')
        #ax.plot(trees[i].z_tree, (trees[i].M_tree), lw=2.5, label=f'Main Progenitor ({descendant_halo_masses[i]:.2e})')
        
        ax.plot(redshifts, Mh[i,0,:], lw=2.5, ls='--', label=f'BEoRN ({descendant_halo_masses[i]:.2e})')
        ax.set_yscale('log')
    ax.set_xlabel('Redshift')
    ax.set_ylabel('Halo Mass [M$_\\odot$]')
    ax.legend()
    plt.show()

def black_hole_evolution(tree,f0):
    #Compute the black hole mass evolution along the merger tree
    """z_tree = tree.main_branch_history['redshift']
    Mh_tree = tree.main_branch_history['mass_msun']"""
    z_tree = tree[0]
    Mh_tree = tree[1]
    Mbh_tree = np.full(len(z_tree), 0.0)
    print(z_tree)

    #go from high redshift to low redshift and compute the black hole mass at each bin
    for i in range(len(z_tree)-1,-1,-1):
        
        if i < len(z_tree) - 1 and Mbh_tree[i+1] > 0.0:
            Mbh_tree[i] =  Mbh_tree[i+1]*np.exp(A * f0 * (cosmic_time(z_tree[i], parameters)-cosmic_time(z_tree[i+1], parameters)))
        elif Mbh_tree[i] == 0.0 and Mh_tree[i] > 1e5 and 13 < z_tree[i] < 25:
            Mbh_tree[i] = 100.0 #dayal 150 and no later than z=13
    #print(Mbh_tree)
    return Mbh_tree

def compute_merger_tree(descendant_halo_mass,z_max,z0):
    print(z0)
    Mtree_sim = merger_trees.MergerTree(descendant_halo_mass,z0,z_max,np.max([descendant_halo_mass*1e-5,5000.0]))
    Mtree_sim.run(verbose=False)
    z_tree = Mtree_sim.main_branch_history['redshift']
    Mh_tree = Mtree_sim.main_branch_history['mass_msun']
    z_sub = Mtree_sim.subhalo_history['redshift']
    #print("z_sub",z_sub)
    M_sub = Mtree_sim.subhalo_history['mass_msun']
    whole_history = [z_tree, Mh_tree]
    for i in range(len(z_sub)):
        if M_sub[i] > 1e5:
            subhist = compute_merger_tree(M_sub[i],z_max,z_sub[i])
            whole_history.append(subhist)
        else:
            whole_history.append([z_sub[i], M_sub[i], None])
    return whole_history

def compute_merger_tree_and_BH(descendant_halo_mass,z_max,z0,delay,parameters):
     #where f0 is eddington fraction and p is the merger probability
    f0 = parameters.source.f0
    p_merge = parameters.source.p_merge
    xi = parameters.source.p_merge
    M_seed = parameters.source.M_seed
    Mtree_sim = merger_trees.MergerTree(descendant_halo_mass,z0,z_max,np.max([descendant_halo_mass*1e-5,1000000.0]))
    Mtree_sim.run(verbose=False)
    z_tree = np.array(Mtree_sim.main_branch_history['redshift'].tolist())
    t_tree = cosmic_time(z_tree,parameters)
    Mh_tree = np.array(Mtree_sim.main_branch_history['mass_msun'].tolist()) 
    z_sub = np.array(Mtree_sim.subhalo_history['redshift'].tolist())
    M_sub = np.array(Mtree_sim.subhalo_history['mass_msun'].tolist())
    whole_history = [z_tree, Mh_tree]
    #print("len z_tree", len(z_tree))
    #BH main branch history
    Mbh_tree = np.full(len(z_tree), 0.0)
    Mbh_delay = np.full(len(z_tree), 0.0)
    BH_history = [z_tree, Mbh_tree]
    BH_to_merge = []

    #get the mergers indexes 
    nearest_long = np.abs(z_sub[:, None] - z_tree[None, :]).argmin(axis=1)

    


    #go through the history of the halo from high redshift to low redshift
    for i in range(len(z_tree)-1,-1,-1):

        #either seed a BH or grow the BH from the previous redshift bin
        if i < len(z_tree) - 1 and Mbh_tree[i+1] > 0.0:
            Mbh_tree[i] =  Mbh_tree[i+1]*np.exp(A * f0 * (cosmic_time(z_tree[i], parameters)-cosmic_time(z_tree[i+1], parameters)))
        elif Mbh_tree[i] == 0.0 and Mh_tree[i] > 1e5 and 13 < z_tree[i]<25:
            Mbh_tree[i] = M_seed #dayal 150 and no later than z=13

        
        #for a massive enough subhalo compute the history
        short_idx = np.where(nearest_long == i)[0]

        for j in short_idx:
            if M_sub[j] > 1e5:
                subhist = compute_merger_tree_and_BH(M_sub[j],z_max,z_sub[j],delay,parameters)
                whole_history.append(subhist[0])

                #add BHs from previous not yet merged to delay
                for k in range(len(subhist[2])):
                    time_delay = subhist[2][k][0]
                    delayed_idx = np.argmax(-np.abs(time_delay-t_tree))
                    if delayed_idx == 0:
                        BH_to_merge.append([time_delay,subhist[2][k][1]])
                    else:
                        Mbh_delay[delayed_idx] += subhist[2][k][1]

                #probability to merge
                if M_sub[j]/Mh_tree[i] > xi and random() < p: 
                    BH_history.append(subhist[1])
                    
                    #Mbh_tree[i] += subhist[1][1][0]
                    #add the BH mass to the time where the BH merges no eddington inbetween
                    if delay == 1:
                        timing = time()
                        time_delay = cosmic_time(z_tree[i],parameters)+merging_time(z_tree[i],Mh_tree[i],M_sub[j],parameters)
                        
                        delayed_idx = np.argmax(-np.abs(time_delay-t_tree))
                        if delayed_idx == 0:
                            BH_to_merge.append([time_delay,subhist[1][1][0]])
                        else:
                            Mbh_delay[delayed_idx] += subhist[1][1][0]
                        #print(delayed_idx,i-delayed_idx,len(z_tree))
                    else:
                        Mbh_tree[i] += subhist[1][1][0]
                    #print("this costs:",time()-timing)
            else:
                #no BH because lower mass than 10^5
                whole_history.append([z_sub[j], M_sub[j], None])
        #add masses from mergers, after computing mergers in case instant merge
        Mbh_tree[i] += Mbh_delay[i]
    BH_history[1] = Mbh_tree
    #print(Mbh_tree)
    #print("z_sub",z_sub)
    return whole_history, BH_history, BH_to_merge

def get_main(BH_hist,parameters):
    MBH = BH_hist[1]
    z = BH_hist[0]

    dMBH_dt = np.zeros((len(z)))

    dMBH_dt[:-1] = (MBH[1:]-MBH[:-1])/(z[:-1]-z[1:])* dzdt(z[1:],parameters) 

    return MBH,dMBH_dt
