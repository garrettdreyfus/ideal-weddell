from spod_mitgcm.generate_experiment import create_experiment
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.interpolate import pchip_interpolate
from scipy.ndimage import binary_dilation as bd
import ipdb
from densmdjwf import densmdjwf
import numpy as np

def gen_rand_field(lambda_val, W, Frms, Nx, Ny, Lx, Ly):
    # THIS FUNCTION IS TAKEN FROM ANDREW L. STEWART and translated to python using gemini
    """
    Generates a random two-dimensional field. Useful for creating random 
    initial conditions or random topography.
    
    Parameters
    ----------
    lambda_val : float
        Characteristic spectral wavelength.
    W : float or None
        Exponential width in spectral space. If None or empty, defaults to 
        1/8 * wavenumber corresponding to lambda.
    Frms : float
        RMS amplitude of the output field.
    Nx, Ny : int
        Grid size in zonal and meridional directions.
    Lx, Ly : float
        Domain lengths in zonal and meridional directions.

    Returns
    -------
    F : ndarray of shape (Nx, Ny)
        Random two-dimensional field.
    """
    # Spectral grids using fftfreq (scaled by 2*pi/L)
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=Lx / Nx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=Ly / Ny)
    
    # 2D grid matching MATLAB's meshgrid behavior
    K_xkl, K_ykl = np.meshgrid(kx, ky, indexing='ij')
    
    # Most energetic wavenumber
    K_0 = 2 * np.pi / lambda_val
    
    # Exponential width of energy band in wavenumber space
    if W is None or (isinstance(W, (list, np.ndarray)) and len(W) == 0):
        W = K_0 / 8.0

    # Wavenumber magnitude
    K = np.sqrt(K_xkl**2 + K_ykl**2)
    
    # Random phases
    theta = 2 * np.pi * np.random.rand(Nx, Ny)
    
    # Calculate spectral amplitudes (suppressing division-by-zero warning at K=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        psi_fft = (K**(-1.0)) * np.exp(-((K - K_0) / W)**2) * np.exp(1j * theta)

    # Avoid infinite mode-0 amplitude (0-based indexing in Python)
    psi_fft[0, 0] = 0.0

    # Transform back to real space
    F = np.real(np.fft.ifft2(psi_fft))

    # Normalize so that RMS is Frms
    rms = np.sqrt(np.mean(F**2))
    if rms > 0:
        F = F * (Frms / rms)

    return F

def generate_bathymetry(params,debug = False):

    bathfname = params['mitgcm']['core']['parm05']['bathyFile']['value']
    icefname = params['mitgcm']['shelfice']['SHELFICEtopoFile']['value']
    iceloadfname = params['mitgcm']['shelfice']['SHELFICEloadAnomalyFile']['value']

    Nx,Ny = params['mitgcm']['comp']['Nx'],params['mitgcm']['comp']['Ny']
    Lx,Ly = params['user']['Lx'],params['user']['Ly']
    wap_top = params['user']['wap_top']
    wap_east = params['user']['wap_east']
    weddell_top = params['user']['weddell_top']
    weddell_bottom = params['user']['weddell_bottom']
    weddell_eastern_extent = params['user']['weddell_eastern_extent']
    reentrance = params['user']['reentrance_start']
    ridge_extent = params['user']['ridge_extent']

    m1km = 1000
    x = np.linspace(0,Lx,Nx)
    y = np.linspace(0,Ly,Ny)
    X,Y = np.meshgrid(x,y)

    Ho = params['user']['Ho']

    h = -Ho * np.ones((Ny, Nx))
    icedraft = np.zeros((Ny, Nx))


    h[(Y<wap_top) & (X<wap_east)] = 0
    h[(Y<weddell_top) & (X>weddell_eastern_extent)] = 0
    circle_mask = -Ho*np.astype((np.sqrt((X-(weddell_eastern_extent+wap_east)/2)**2 + (Y-(weddell_top))**2)<(weddell_top-weddell_bottom)),float)
    h[(X>wap_east) & (X<weddell_eastern_extent) & (Y<weddell_top)] = circle_mask[(X>wap_east) & (X<weddell_eastern_extent) & (Y<weddell_top)]
    shelves = ['shelf1','shelf2']

    h[(X>reentrance) & (Y<wap_top) & (Y>weddell_top)] = -Ho*np.astype(Y>(X-reentrance)*(wap_top-weddell_top)/(Lx-reentrance)+weddell_top,float)[(X>reentrance) & (Y<wap_top) & (Y>weddell_top)] 

    # h[(Y<wap_top+50000) & (Y>wap_top-50000) & (X>wap_east+500000) & (X<wap_east+ridge_extent)] = -500

    tanh_mask = np.zeros(h.shape,dtype=float)
    tanh_mask = (h==0).astype(float)
    shelf_count = int(400000/(Lx/Nx))
    for i in range(shelf_count):
        tanh_mask += bd(tanh_mask!=0).astype(float)

    tanh_mask[h==0]=0
    tanh_mask[tanh_mask!=0] = (shelf_count-tanh_mask[tanh_mask!=0]+1)/shelf_count
    tanh_mask[tanh_mask!=0] = np.tanh(((-tanh_mask[tanh_mask!=0]))) * Ho
    h[tanh_mask!=0] = tanh_mask[tanh_mask!=0]

    mask = (Y<wap_top+50000) & (Y>wap_top-50000) & (X>wap_east+1000000) & (X<wap_east+ridge_extent)
    tanh_mask = np.zeros(h.shape,dtype=float)
    tanh_mask = (mask).astype(float)
    for i in range(shelf_count):
        tanh_mask += bd(tanh_mask!=0).astype(float)
    tanh_mask[mask]=0
    tanh_mask[tanh_mask!=0] = (shelf_count-tanh_mask[tanh_mask!=0]+1)/shelf_count
    tanh_mask[tanh_mask!=0] = -500 -np.tanh(((-tanh_mask[tanh_mask!=0]))) * (-500-Ho)
    h[mask] = -500
    h[tanh_mask!=0] = tanh_mask[tanh_mask!=0]


    h = gaussian_filter(h, sigma=1)

    
    for shelf in shelves:
        s_west = params['user'][f'{shelf}_west']
        s_east = params['user'][f'{shelf}_east']
        s_north = params['user'][f'{shelf}_north']
        s_south = params['user'][f'{shelf}_south']
        s_d = params['user'][f'{shelf}_draft']
        s_shelf = params['user'][f'{shelf}_continental_shelf_depth']
        s_gl = params['user'][f'{shelf}_gl']
        mask = (X>s_west) & (X<s_east) & (Y<s_north) & (Y>s_south)
        h[mask] = ((Y-s_south)*(s_shelf-s_gl)/(s_north-s_south)+s_gl)[mask]
        icedraft[mask] = ((Y-s_south)*(s_d-s_gl)/(s_north-s_south)+(s_gl+100))[mask]


    h[(icedraft==0) & (h>-100)] = 0
    h[(icedraft !=0) & ((icedraft-h)<50)] = icedraft[(icedraft !=0) & ((icedraft-h)<50)]-50
    h[0,:] = 0
    h_rand = gen_rand_field(200000,None,500,Nx,Ny,Lx,Ly)
    thickness = icedraft-h
    h = h + h_rand.T*np.minimum(thickness/1500,1)


    if debug:
        plt.pcolormesh(X,Y,h,vmin=-4000,vmax=-200)
        plt.colorbar()
        plt.contour(X,Y,h,levels=[-800])
        plt.show()

        plt.pcolormesh(X,Y,(np.abs(icedraft-h)),vmax=1000)
        plt.colorbar()
        plt.contour(X,Y,h,levels=[-800])
        plt.show()

    h.astype('>f8').tofile(params['system']['out_path']+"/input/"+bathfname)
    icedraft.astype('>f8').tofile(params['system']['out_path']+"/input/"+icefname)

    SHELFICEloadAnomaly = np.zeros((Ny, Nx))
    rhoConst = params['mitgcm']['core']['parm01']['rhoConst']['value']
    g = params['mitgcm']['core']['parm01']['gravity']['value']
    rhoShelfIce = params['mitgcm']['shelfice']['rhoShelfIce']['value']
    zz = params['user']['zz']
    dz = params['user']['dz']
    Nr = params['mitgcm']['comp']['Nr']
    tNorth = params['user']['tNorth']
    sNorth = params['user']['sNorth']
    params['user']['h'] = h
    params['user']['icedraft'] = icedraft
    Pa1dbar = 1e4

    for i in range(Ny):
        for j in range(Nx):
            SHELFICEloadAnomaly[i, j] = 0.0  # Optional: already initialized to 0 by np.zeros
            for k in range(Nr):
                if zz[k] < icedraft[i, j]:
                    break
                Pressure = -rhoConst * g * zz[k]
                rhoShelfIce = densmdjwf(sNorth[k], tNorth[k], Pressure / Pa1dbar)
                SHELFICEloadAnomaly[i, j] += (g * (rhoShelfIce - rhoConst) * dz[k])

    SHELFICEloadAnomaly.astype('>f8').tofile(params['system']['out_path']+"/input/"+iceloadfname)

    return params

def generate_hydrography(params,debug = False, mode="warm"):
    tempfname = params['mitgcm']['core']['parm05']['hydrogThetaFile']['value']
    saltfname = params['mitgcm']['core']['parm05']['hydrogSaltFile']['value']
    zz = params['user']['zz']

    tNoise = 0.001;  
    sNoise = 0.0001;

    Nx,Ny,Nr = params['mitgcm']['comp']['Nx'],params['mitgcm']['comp']['Ny'], params['mitgcm']['comp']['Nr']
    Lx,Ly = params['user']['Lx'],params['user']['Ly']

    hydroTh = np.ones((Nr,Ny,Nx))
    hydroSa = np.ones((Nr,Ny,Nx))

    if mode == "warm":
        s_bot = 34.65
        pt_bot = -0.5
        s_mid = 34.67
        pt_mid = 1.0
        s_surf = 34.15
        pt_surf = -1.8
    else:
        s_surf = 34.2
        s_mid = 34.5
        s_bot = 34.8

        # Using hasattr assuming experiment_parameters is an object (like a dataclass or SimpleNamespace).
        # If it is a dictionary, use: if 'saltbump' in experiment_parameters:
        if hasattr(experiment_parameters, 'saltbump'):
            s_mid += experiment_parameters.saltbump
            s_bot += experiment_parameters.saltbump

        pt_surf = -1.8
        pt_mid = -1.8
        pt_bot = -1.8

    Zsml = -50

    Zcdw_pt = -400
    Zcdw_s = Zcdw_pt - 100 

    # Artificially construct a hydrographic profile
    H_hydro = 4000
    depth_North_pt = np.array([-H_hydro, (-H_hydro + 3 * Zcdw_pt) / 4, Zcdw_pt, Zsml, 0])
    depth_North_s = np.array([-H_hydro, (-H_hydro + 3 * Zcdw_s) / 4, Zcdw_s, Zsml, 0])
    ptemp_North = np.array([pt_bot, (pt_bot + pt_mid) / 2, pt_mid, pt_surf, pt_surf])
    salt_North = np.array([s_bot, (s_bot + s_mid) / 2, s_mid, s_surf, s_surf])

    tNorth = pchip_interpolate(depth_North_pt, ptemp_North, zz)
    sNorth = pchip_interpolate(depth_North_s, salt_North, zz)

    if debug:
        plt.plot(tNorth,zz)
        plt.show()

    hydroTh[:] = tNorth[:, np.newaxis, np.newaxis]
    hydroSa[:] = sNorth[:, np.newaxis, np.newaxis]

    ### Add some random noise  
    hydroTh = hydroTh + tNoise*(2*np.random.rand(Nr,Ny,Nx)-1)
    hydroSa = hydroSa + sNoise*(2*np.random.rand(Nr,Ny,Nx)-1)  

    ### Write to data files
    hydroTh.astype('>f8').tofile(params['system']['out_path']+"/input/"+tempfname)
    hydroSa.astype('>f8').tofile(params['system']['out_path']+"/input/"+saltfname)

    tNorth_b = np.ones((Nr,Nx))
    tNorth_b[:] = tNorth[:,np.newaxis]
    sNorth_b = np.ones((Nr,Nx))
    sNorth_b[:] = sNorth[:,np.newaxis]
    tNorth_b.astype('>f8').tofile(params['system']['out_path']+"/input/"+params['mitgcm']['obcs']['parm01']['OBNtFile']['value'])
    sNorth_b.astype('>f8').tofile(params['system']['out_path']+"/input/"+params['mitgcm']['obcs']['parm01']['OBNsFile']['value'])
    (np.zeros([Ny,Nx])).astype('>f8').tofile(params['system']['out_path']+"/input/"+params['mitgcm']['obcs']['parm01']['OBNuFile']['value'])  
    (np.zeros([Ny,Nx])).astype('>f8').tofile(params['system']['out_path']+"/input/"+params['mitgcm']['obcs']['parm01']['OBNvFile']['value']) 

    params['user']['tNorth'] = tNorth
    params['user']['sNorth'] = sNorth

    if debug:
        plt.plot(tNorth,zz)
        plt.show()
        plt.plot(sNorth,zz)
        plt.show()

    return params

def generate_surface_forcing(params,debug = False):
    meridwindfname = params['mitgcm']['core']['parm05']['meridWindFile']['value']
    zonalwindfname = params['mitgcm']['core']['parm05']['zonalWindFile']['value']
    qnetfname = params['mitgcm']['core']['parm05']['surfQnetFile']['value']
    saltfluxfname = params['mitgcm']['core']['parm05']['saltFluxFile']['value']

    Nx,Ny,Nr = params['mitgcm']['comp']['Nx'],params['mitgcm']['comp']['Ny'], params['mitgcm']['comp']['Nr']
    Lx,Ly = params['user']['Lx'],params['user']['Ly']

    yy = np.linspace(0,Ly,Ny)
    xx = np.linspace(0,Lx,Nx)

    zonalforce = pchip_interpolate([0,500,2000,3000], [0,-0.025,0.1,0], yy/1000)

    qnet = pchip_interpolate([0,500,2000,3000], (10**-8)*np.asarray([0,-1,0.5,0.3]), yy/1000)

    saltflux = np.zeros([Ny,Nx])

    h = params['user']['h']
    icedraft = params['user']['icedraft']

    coastmask = np.logical_and(bd(((icedraft!=0) | (h==0)),iterations = 5),((icedraft==0) & (h!=0)))

    saltflux[coastmask] = -2.5*10**(-3)


    if debug:
        fig, ((ax1,ax2),(ax3,ax4)) = plt.subplots(2,2)
        ax1.plot(zonalforce,yy/1000)
        ax1.set_xlabel("Zonal wind forcing")
        ax1.set_ylabel("Meridional distance (km)")

        ax2.plot(qnet,yy/1000)
        ax2.set_xlabel("Surface forcing")
        ax2.set_ylabel("Meridional distance (km)")

        im = ax3.pcolormesh(xx/1000,yy/1000,saltflux)
        ax3.set_xlabel("X (km)")
        ax3.set_ylabel("Y (km)")
        plt.colorbar(im)

        plt.show()

    qnet = np.repeat(qnet[:,np.newaxis], Nx, axis=1)
    zonalforce = np.repeat(zonalforce[:,np.newaxis], Nx, axis=1)

    (np.zeros([Ny,Nx])).astype('>f8').tofile(params['system']['out_path']+"/input/"+meridwindfname)  
    (saltflux).astype('>f8').tofile(params['system']['out_path']+"/input/"+saltfluxfname)  
    (zonalforce*0.5).astype('>f8').tofile(params['system']['out_path']+"/input/"+zonalwindfname)  
    (qnet).astype('>f8').tofile(params['system']['out_path']+"/input/"+qnetfname)  

    return params

def configuration_summary(params):
    tempfname = params['mitgcm']['core']['parm05']['hydrogThetaFile']['value']
    saltfname = params['mitgcm']['core']['parm05']['hydrogSaltFile']['value']
    bathfname = params['mitgcm']['core']['parm05']['bathyFile']['value']
    icefname = params['mitgcm']['shelfice']['SHELFICEtopoFile']['value']
    iceloadfname = params['mitgcm']['shelfice']['SHELFICEloadAnomalyFile']['value']
    meridwindfname = params['mitgcm']['core']['parm05']['meridWindFile']['value']
    zonalwindfname = params['mitgcm']['core']['parm05']['zonalWindFile']['value']
    qnetfname = params['mitgcm']['core']['parm05']['surfQnetFile']['value']
    saltfluxfname = params['mitgcm']['core']['parm05']['saltFluxFile']['value']




params = create_experiment('config.yaml',[generate_hydrography,generate_bathymetry,generate_surface_forcing])
