from typing import List, Optional
import numpy as np
import numpy.typing as npt
import pandas as pd
import math
import networkx as nx

from utils.help_functions import *

# One definition of the vibration windows (cm^-1), used by every entry point and GUI. The
# lower edges keep C=O / C=N / aromatic C=C. The stretch upper edge sits above unscaled
# harmonic X-H stretches (DFT N-H 3550-3700, free O-H up to ~3850): the old 3500 excluded
# them, so an N-H stretch silently returned a C=O. The bend upper edge stops below every
# X-H stretch: for two H on one centre the antisymmetric C-H stretch beats the H-C-H bend
# on |d1 x d2|, so a wider bend window reported a stretch.
STRETCH_WINDOW = (1400, 4000)
BEND_MIN_FREQUENCY = 1300
BEND_MAX_FREQUENCY = 1800


def as_pairs(x):
    """[a, b] or (a, b) -> [[a, b]]; a list/tuple of pairs -> list of lists."""
    if len(x) and isinstance(x[0], (list, tuple, np.ndarray)):
        return [list(p) for p in x]
    return [list(x)]

def find_atoms_with_similar_amplitude(
    vibration_mode_dict: dict,
    coordinates_array: np.ndarray,
    atom_pair: list,
    similarity_tol: float = 0.1,   # 10% similarity by default
    amplitude_type: str = "projection"  # or "norm"
):
    """
    For each vibration mode (by frequency), find atoms with similar amplitude of motion to the given atom pair.

    Parameters
    ----------
    vibration_mode_dict: dict
        {frequency: np.ndarray of shape (n_atoms, 3)}
    coordinates_array: np.ndarray
        shape (n_atoms, 3), the geometry of the molecule
    atom_pair: list of int
        Indices of two atoms
    similarity_tol: float
        Relative tolerance for "similar" amplitude (e.g., 0.1 for ±10%)
    amplitude_type: str
        'projection' to use the bond direction, or 'norm' for total displacement

    Returns
    -------
    List of dicts with keys:
        'frequency', 'pair_amplitude', 'similar_atoms', 'similar_amps'
    """
    results = []
    bond_vec = coordinates_array[atom_pair[0]] - coordinates_array[atom_pair[1]]
    bond_vec_norm = bond_vec / np.linalg.norm(bond_vec)

    for freq, displacements in vibration_mode_dict.items():
        if amplitude_type == "projection":
            # For the atom pair, sum of absolute projections
            pair_amp = (
                abs(np.dot(displacements[atom_pair[0]], bond_vec_norm)) +
                abs(np.dot(displacements[atom_pair[1]], bond_vec_norm))
            )
            # All atom amplitudes (projection)
            atom_amps = [abs(np.dot(vec, bond_vec_norm)) for vec in displacements]
        elif amplitude_type == "norm":
            pair_amp = (
                np.linalg.norm(displacements[atom_pair[0]]) +
                np.linalg.norm(displacements[atom_pair[1]])
            )
            atom_amps = [np.linalg.norm(vec) for vec in displacements]
        else:
            raise ValueError("amplitude_type must be 'projection' or 'norm'")

        # Find atoms not in atom_pair with similar amplitude
        similar_atoms = [
            i for i, amp in enumerate(atom_amps)
            if i not in atom_pair and np.isclose(amp, pair_amp, rtol=similarity_tol)
        ]
        similar_amps = [atom_amps[i] for i in similar_atoms]

        results.append({
            "frequency": freq,
            "pair_amplitude": pair_amp,
            "similar_atoms": similar_atoms,
            "similar_amps": similar_amps
        })
    return results

def build_vibration_mode_dict(vibration_dict, info_df):
    """
    Returns:
        vibration_mode_dict: {frequency: np.array shape (n_atoms, 3)}
    """
    n_atoms = len(vibration_dict)

    # Use the minimum number of modes across all atoms (in case of mismatch)
    n_modes_per_atom = [np.array(v).shape[0] for v in vibration_dict.values()]
    min_modes = min(n_modes_per_atom)

    frequencies = info_df['Frequency'].values

    vibration_mode_dict = {}
    for i, freq in enumerate(frequencies[:min_modes]):
        mode_displacements = np.vstack([
            np.array(vibration_dict[f'vibration_atom_{atom_idx+1}'])[i]
            for atom_idx in range(n_atoms)
        ])  # shape (n_atoms, 3)
        
        vibration_mode_dict[freq] = mode_displacements
    
    return vibration_mode_dict

def calc_max_frequency_magnitude(vibration_array: npt.ArrayLike, info_df: pd.DataFrame,
                                 threshhold: int = 1500) -> pd.DataFrame:  ##add option to return ordered_info_df-like dot.prod.info
    """
    a function that gets vibration and info dataframes and returns
    the frequecy and IR with the max magnitude for the vibration.
    splits the coordinates of vibration to 3 coordinates and calculates the magnituede. takes frequencys greter than 1500
    and returns the frequency and IR corresponding to max magnitude.

    Parameters
    ----------
    vibration_array: np.array
        organized vibration file in array.
    info_df: np.dataframe
        organized info file in dataframe.
    threshhold: int
        the threshhold for the frequency. default is 1500.
        Frequency      IR
   0      20.3253  0.0008
   1      25.3713  0.0023
   2      29.0304  0.0019

    Returns
    -------
    dataframe
        max frequency and IR for specific vibration.

    Output:
                                    54
            Frequency         1689.5945
            IR intensity        6.5260
    """

    magnitude = np.linalg.norm(vibration_array, axis=1)
    df = info_df.T
    df['magnitude'] = magnitude
    outer_finger = (df['Frequency'].astype(float) > threshhold)
    index_max = df[outer_finger]['magnitude'].idxmax()
    return info_df[index_max]


def check_pair_in_bonds(pair, bonds_df):  ##help functions for gen_vibration
    """
    a function that checks that the all given atom pair exists as a bond in the bonds_df
    """
    bonds_list = (bonds_df.astype(int)).values.tolist()
    pair = [int(a) for a in pair]
    bool_check = (pair in bonds_list) or (pair[::-1] in bonds_list)
    
    return bool_check


def vibrations_dict_to_list(vibration_dict: dict, vibration_atom_nums: list[int]):
    """
    a function that gets a vibration dictionary and a list of atom numbers and returns a list of vibration arrays
    for each atom number.
    ----------
    vibration_dict : dict
        dictionary containing vibration arrays.
    vibration_atom_nums : list
        a list of chosen atoms to get vibration for.
    Returns
    -------
    vibration_array_pairs ([0]) : list
    containing the arrays from the vibration file, each variable containing two
    arrays corresponding to the bond pairs
        .
    vibration_array_list ([1]): list
        containing all vibration array coordinates.

    """
    try:
        vibration_array_list = [vibration_dict[f'vibration_atom_{num}']for num in vibration_atom_nums] 
    except Exception as e:
        return print('Error: no vibration for those atoms-pick another one')
    vibration_array_pairs = list(
        zip(vibration_array_list[::2], vibration_array_list[1::2]))  # [::2] means every second element
    return vibration_array_pairs, vibration_array_list  ##optional- do not split to pairs
    


def calc_vibration_dot_product(extended_vib_df, coordinates_vector):
    # the same dot per mode, on numpy rows rather than one pandas row lookup per mode
    first = extended_vib_df[[0, 1, 2]].to_numpy(float)
    second = extended_vib_df[[3, 4, 5]].to_numpy(float)
    return [abs(np.dot(a, coordinates_vector)) + abs(np.dot(b, coordinates_vector)) for a, b in zip(first, second)]

def extended_df_for_stretch(vibration_dict: dict, info_df:pd.DataFrame,atom_pair,threshhold: int = 1400, upper_threshold: int = STRETCH_WINDOW[1]):
    vibration_array_pairs,_= vibrations_dict_to_list(vibration_dict, atom_pair)
    array=pd.DataFrame(np.hstack([vibration_array_pairs[0][0],vibration_array_pairs[0][1]]))
    df=pd.concat([array,info_df['Frequency']],axis=1)
    filter_df=df[df['Frequency']>threshhold]
    if upper_threshold:
        filter_df=filter_df[filter_df['Frequency']<upper_threshold]
    return filter_df


# def calc_vibration_dot_product_from_pairs(coordinates_array: npt.ArrayLike,
#                                           vibration_dict: dict,
#                                           atom_pair: list, info_df: pd.DataFrame, operation:str='dot',threshold=3000 , vibration_mode_dict = None) -> List[float]:
#     """
#     Calculates the dot product between a vibration mode vector and the bond vector between two atoms.

#     Parameters
#     ----------
#     coordinates_array: np.array
#         An array of x, y, z coordinates for each atom in the molecule.
#     vibration_dict: dict
#         A dictionary where the keys are atom indices and the values are numpy arrays representing the
#         x, y, z components of the vibration mode vectors for that atom.
#     atom_pairs: list
#         A list of pairs of atom indices representing the bond vectors to calculate the dot product with.

#     Returns
#     -------
#     vibration_dot_product: list
#         A list of dot products between each vibration mode vector and the bond vector between the two atoms
#         in each pair in `atom_pairs`.
#     """
    
#     atoms = adjust_indices(atom_pair)
#     extended_df=extended_df_for_stretch(vibration_dict,info_df,atom_pair,threshold)
#     print(f'extended_df shape: {extended_df}')
#     coordinates_vector=coordinates_array[atoms[0]]-coordinates_array[atoms[1]]
#     vibration_dot_product = calc_vibration_dot_product(extended_df, coordinates_vector)
#     extended_df['Amplitude']=vibration_dot_product
#     ## add the frequency to the extended_df
#     extended_df['Frequency'] = info_df['Frequency']
#     # take the frequency of the highest amplitude, got to vibration_mode_dict and find the atoms with similar amplitude, using the new bond vector
   
#     extended_df.reset_index(drop=True,inplace=True)

def check_directional_symmetry(vec1, vec2, threshold=0.0):
    """Helper to classify alignment as symmetric/asymmetric."""
    v1 = np.array(vec1)
    v2 = np.array(vec2)
    v1n = v1 / np.linalg.norm(v1) if np.linalg.norm(v1) > 0 else v1
    v2n = v2 / np.linalg.norm(v2) if np.linalg.norm(v2) > 0 else v2
    sim = np.dot(v1n, v2n)

    if sim > threshold:
        return "asymmetric", sim
    elif sim < threshold:
        return "symmetric", sim
    else:
        return "unclear", sim



def calc_vibration_dot_product_from_pairs(
    coordinates_array: np.ndarray,
    vibration_dict: dict,
    atom_pair: list,
    info_df: pd.DataFrame,
    operation: str = 'dot',
    threshold: float = 1600,
    upper_threshold: float = STRETCH_WINDOW[1],
    vibration_mode_dict: dict = None,
    similarity_tol: float = 0.1
) -> pd.DataFrame:
    """
    Calculates the dot product between vibration mode vectors and the bond vector between two atoms.
    For the two highest-amplitude modes, checks vector alignment and tags as symmetric/asymmetric.
    Adds original coordinates of top moving atoms for each mode for comparison/plotting.
    """

    atoms = adjust_indices(atom_pair)
    extended_df = extended_df_for_stretch(vibration_dict, info_df, atom_pair, threshold, upper_threshold)
    coordinates_vector = coordinates_array[atoms[0]] - coordinates_array[atoms[1]]
    vibration_dot_product = calc_vibration_dot_product(extended_df, coordinates_vector)
    extended_df['Amplitude'] = vibration_dot_product

    # Add frequency column (ensure alignment)
    if 'Frequency' not in extended_df.columns:
        extended_df['Frequency'] = info_df.loc[extended_df.index, 'Frequency'].values

    extended_df.reset_index(drop=True, inplace=True)
    return extended_df
    # tag_results = []

    # # Now: for the two highest amplitude modes, do symmetry tagging
    # if vibration_mode_dict is not None and not extended_df.empty:
    #     # Get indices for top 2 amplitudes
    #     top_idxs = extended_df['Amplitude'].abs().nlargest(2).index.tolist()
    #     # tag_results = []
        
    #     tag_list = []
    #     for idx in top_idxs:
    #         freq = extended_df.loc[idx, 'Frequency']
    #         amp = extended_df.loc[idx, 'Amplitude']
    #         freq_key = freq
    #         if freq_key in vibration_mode_dict:
    #             mode_vectors = vibration_mode_dict[freq_key]  # shape: (n_atoms, 3)
    #         else:
    #             mode_vectors = list(vibration_mode_dict.values())[idx]
    #         # Get amplitudes of each atom for this mode
          
    #         amplitudes = np.linalg.norm(mode_vectors, axis=1)
    #         # Sort by closeness to 'amp'
    #         sorted_idx = np.argsort(np.abs(amplitudes - amp))

    #         first_atom = sorted_idx[0]
    #         second_atom = sorted_idx[1] if len(sorted_idx) > 1 else first_atom
            
    #         min_ratio = 0.5
    #         if amplitudes[second_atom] < min_ratio * amplitudes[first_atom]:

    #             tag = "insufficient_second_movement"
    #             sim = np.nan
    #             print(f"Second atom (index {second_atom}) movement ({amplitudes[second_atom]:.3f}) is less than half of first atom ({amplitudes[first_atom]:.3f} , {first_atom}) for mode {idx} (skipping symmetry tag).")
    #             vibration_df, idx = calc_max_frequency_gen_vibration(extended_df)
    #             vibration_df.rename(index={idx: f'Stretch_{atom_pair[0]}_{atom_pair[1]}'})
    #             return vibration_df
                
    #         else:
             

    #             if first_atom > second_atom:
    #                 first_atom, second_atom = second_atom, first_atom
    #             vec1 = mode_vectors[first_atom]
    #             vec2 = mode_vectors[second_atom]
                
    #             tag, sim = check_directional_symmetry(vec1, vec2)
    #             # print atoms and amplitudes
    #             print(f"Mode {idx}: Atoms {first_atom} and {second_atom} with amplitudes {amplitudes[first_atom]:.3f} and {amplitudes[second_atom]:.3f}, similarity: {sim:.3f}")
    #             Amplitude= amp
    #             tag+=f'_Stretch_{atom_pair[0]}_{atom_pair[1]}'
    #             tag_results.append({
    #                 'Frequency': freq,
    #                 'Amplitude': Amplitude,
    #             })
    #             tag_list.append(tag)
                
    #     tag_df = pd.DataFrame(tag_results,index=tag_list) 
    #     # check tag list, if its the same tag for both , check symmetry of vec from third_atom and forth_atom
    #     if len(tag_list) == 2 and tag_list[0] == tag_list[1]:
    #         print(f"Both modes have the same tag: {tag_list[0]}. Checking symmetry with third and fourth atoms.")
    #         tag_results_backup = []
    #         tag_list_backup = []
    #         for idx in top_idxs:
    #             freq = extended_df.loc[idx, 'Frequency']
    #             amp = extended_df.loc[idx, 'Amplitude']
    #             freq_key = freq
    #             if freq_key in vibration_mode_dict:
    #                 mode_vectors = vibration_mode_dict[freq_key]  # shape: (n_atoms, 3)
    #             amplitudes= np.linalg.norm(mode_vectors, axis=1)
    #             sorted_idx = np.argsort(np.abs(amplitudes))[::-1]
    #             third_atom = sorted_idx[2] if len(sorted_idx) > 2 else first_atom
    #             fourth_atom = sorted_idx[3] if len(sorted_idx) > 3 else second_atom
    #             vec3 = mode_vectors[third_atom]
    #             vec4 = mode_vectors[fourth_atom]
                
    #             tag, sim = check_directional_symmetry(vec3, vec4)
    #             tag += f'_Stretch_{atom_pair[0]}_{atom_pair[1]}'
    #             tag_results_backup.append({
    #                 'Frequency': freq,
    #                 'Amplitude': Amplitude,
    #             })
    #             tag_list_backup.append(tag)
            
    #         tag_df = pd.DataFrame(tag_results_backup,index=tag_list_backup)

    #     print(tag_df, "\nWe strongly recommend to visualize the vibration modes to confirm the symmetry/asymmetry.")
        # return tag_df

def calc_max_frequency_gen_vibration(extended_df):  ## fix so 0 is IR and 1 is frequency
    """
    a function that gets info dataframe and vibration dot product and returns the max frequency and IR for each vibration.
    Parameters
    ----------
    vibration_dot_product: list
        list of dot product for each vibration.
    info_df:
        Frequency      IR
   0      20.3253  0.0008
   1      25.3713  0.0023
   2      29.0304  0.0019
    threshhold: int
        the threshhold for the frequency. default is 500.
    Returns
    -------
    IR            0.556928
    Frequency  1124.742600
    IR            0.403272
    Frequency  1128.584700
    """

    # df=pd.DataFrame(np.vstack([vibration_dot_product, (info_df)['Frequency']]),
    #                         index=XYZConstants.VIBRATION_INDEX.value).T
    
    index_max=extended_df['Amplitude'].idxmax()

    max_frequency_vibration=(pd.DataFrame(extended_df.iloc[index_max]).T)[XYZConstants.VIBRATION_INDEX.value]

    return max_frequency_vibration, index_max


def vibration_ring_array_list_to_vector(vibration_array_list: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """
    A function that receives a list of vibration arrays, representing a ring, and returns the sum of
    the first, third and fifth arrays as one vector and the sum of the second, fourth and sixth arrays as
    another vector. These vectors represent the ring's vibrations.
    Parameters
    ----------
    vibration_array_list: List[np.ndarray]
        A list containing six vibration arrays.
    Returns
    -------
    Tuple[np.ndarray, np.ndarray]:
        A tuple containing two np.ndarray vectors representing the ring's vibrations.
    """
    atom_one,atom_two,atom_three=vibration_array_list[0], vibration_array_list[4],vibration_array_list[2]
    atom_four,atom_five,atom_six=vibration_array_list[1], vibration_array_list[3],vibration_array_list[5]
    vec_sum_1_3_5 = (atom_one+atom_three+atom_five) ## try
    vec_sum_2_4_6 = (atom_two+atom_four+atom_six)

  
    return vec_sum_1_3_5, vec_sum_2_4_6



def get_data_for_ring_vibration(info_df: pd.DataFrame, vibration_array_list: List[np.ndarray],
                                coordinates_vector: np.ndarray) -> pd.DataFrame:
    
    product = [np.dot(row_1, row_2) for row_1, row_2 in zip(*vibration_ring_array_list_to_vector(vibration_array_list))]
    _, vibration_array_list = vibration_ring_array_list_to_vector(vibration_array_list)

    
    sin_angle = [abs(math.sin(calc_angle(row, coordinates_vector))) for row in vibration_array_list]

    data_df = pd.DataFrame(np.vstack([product, (info_df)['Frequency'], sin_angle]),index=['Product','Frequency','Sin_angle'] )
  
    return data_df.T



def get_filter_ring_vibration_df(data_df: pd.DataFrame, prods_threshhold: float = 0.01,
                                 frequency_min_threshhold: float = 1600,
                                 frequency_max_threshhold: float = 1750) -> pd.DataFrame:
    # Filter based on product value
    filter_prods = (abs(data_df[XYZConstants.RING_VIBRATION_INDEX.value[0]]) > prods_threshhold) & \
                   (data_df[XYZConstants.RING_VIBRATION_INDEX.value[0]] != 0)
    filter_frequency = (data_df[XYZConstants.RING_VIBRATION_INDEX.value[1]] > frequency_min_threshhold) & \
                       (data_df[XYZConstants.RING_VIBRATION_INDEX.value[1]] < frequency_max_threshhold)
    # Apply combined filter
    filtered_df = data_df[filter_prods & filter_frequency].reset_index()

    if filtered_df.empty:
        print('No data within the specified thresholds. Adjust your thresholds.')
    
    return filtered_df



def indices_to_coordinates_vector(coordinates_array,indices):
    """
    a function that recives coordinates_array and indices of two atoms
    and returns the bond vector between them
    """
    try:
        if  isinstance(indices[0], (list, np.ndarray, tuple)):
            bond_vector=[(coordinates_array[index[1]]-coordinates_array[index[0]]) for index in indices]
            
        else:
            bond_vector= coordinates_array[indices[1]]-coordinates_array[indices[0]]
    except:
        if  isinstance(indices[0], tuple):
            bond_vector=[(coordinates_array[index[0]]-coordinates_array[index[1]]) for index in indices]
        else:
            bond_vector= coordinates_array[indices[0]]-coordinates_array[indices[1]]

       
    return bond_vector

def get_filtered_ring_df(info_df: pd.DataFrame,
                         coordinates_array: np.ndarray,
                         vibration_dict: dict,
                         ring_atom_indices: list,
                         debug: bool = False) -> pd.DataFrame:
    """
    A function that returns a filtered DataFrame of ring vibrations based on their product, frequency,
    and sin(angle) values.

    Parameters
    ----------
    info_df : pd.DataFrame
        DataFrame with vibrational frequencies/intensities.

    coordinates_array : np.ndarray
        (N_atoms, 3) array of x,y,z coordinates.

    vibration_dict : dict
        Vibrational modes → (freq, intensities, vectors).

    ring_atom_indices : list
        Atom indices defining atoms in the ring.

    debug : bool
        If True, prints debug info at each step.

    Returns
    -------
    filtered_df : pd.DataFrame
        A DataFrame that contains the filtered ring vibrations.
    """

    if debug:
        print(f"\n[DEBUG] --- get_filtered_ring_df called ---")
        print(f"[DEBUG] ring_atom_indices (raw): {ring_atom_indices}")

    # adjust indices
    ring_indices = adjust_indices(ring_atom_indices)
    if debug:
        print(f"[DEBUG] ring_indices (after adjust): {ring_indices}")

    # get coordinate vector
    coordinates_vector = indices_to_coordinates_vector(coordinates_array, ring_indices)[0]
    if debug:
        print(f"[DEBUG] coordinates_vector shape: {coordinates_vector.shape}")
        print(f"[DEBUG] coordinates_vector (first few): {coordinates_vector[:5]}")

    # vibration arrays
    vibration_atom_nums = flatten_list(ring_atom_indices)
    _, vibration_array_list = vibrations_dict_to_list(vibration_dict, vibration_atom_nums)
    if debug:
        print(f"[DEBUG] vibration_atom_nums: {vibration_atom_nums}")
        print(f"[DEBUG] vibration_array_list length: {len(vibration_array_list)}")
        if vibration_array_list:
            print(f"[DEBUG] vibration_array_list[0] shape: {np.shape(vibration_array_list[0])}")

    # build DataFrame
    data_df = get_data_for_ring_vibration(info_df, vibration_array_list, coordinates_vector)
    if debug:
        print(f"[DEBUG] data_df shape: {data_df.shape}")
        print(f"[DEBUG] data_df columns: {list(data_df.columns)}")
        print(f"[DEBUG] data_df head:\n{data_df}")

    # filtering
    filtered_df = get_filter_ring_vibration_df(data_df)
    if debug:
        if filtered_df is None or filtered_df.empty:
            print(f"[DEBUG] filtered_df is empty after filtering")
        else:
            print(f"[DEBUG] filtered_df shape: {filtered_df.shape}")
            print(f"[DEBUG] filtered_df head:\n{filtered_df}")

    return filtered_df



def calc_min_max_ring_vibration(filtered_df: pd.DataFrame, ring_atom_indices: list) -> pd.DataFrame:
    """
    The two ring modes the feature reports: ``cross`` is the mode whose displacement lies most
    along the primary-para axis (smallest sin), ``para`` the one most across it (largest sin).
    Each comes with its frequency and its angle to that axis, asin(Sin_angle) in degrees.

    The angle used to be read from the Frequency column, which the clip to [-1, 1] turned into
    a constant 90 degrees for every molecule.
    """
    import math
    import numpy as np
    import pandas as pd

    sin_col, freq_col = XYZConstants.RING_VIBRATION_INDEX.value[2], XYZConstants.RING_VIBRATION_INDEX.value[1]
    cross_idx = filtered_df[sin_col].idxmin()
    para_idx = filtered_df[sin_col].idxmax()

    def angle(i):
        return math.degrees(math.asin(float(np.clip(filtered_df.loc[i, sin_col], -1.0, 1.0))))

    df = pd.DataFrame(
        [(filtered_df.loc[cross_idx, freq_col], angle(cross_idx),
          filtered_df.loc[para_idx, freq_col], angle(para_idx))],
        columns=XYZConstants.RING_VIBRATION_COLUMNS.value
    )
    df.columns = [f"{col}" for col in df.columns]
    return df


def find_center_atom(atom1: str, atom2: str, adjacency_dict: Dict[str, List[str]]) -> bool:
    
    neighbors1 = adjacency_dict.get(atom1, [])
    neighbors2 = adjacency_dict.get(atom2, [])
 
    
    common_atoms = set(neighbors1).intersection(neighbors2)

    
    return bool(common_atoms)


def create_adjacency_dict_for_pair(bond_df: pd.DataFrame, pair: List[str]) -> Dict[str, List[str]]:
    
    def create_adjacency_list(bond_df: pd.DataFrame) -> Dict[int, List[int]]:
        adjacency_list = {i: [] for i in np.unique(bond_df.values)}
        for atom1, atom2 in bond_df.values:
            adjacency_list[atom1].append(atom2)
            adjacency_list[atom2].append(atom1)
        
        return adjacency_list

    adjacency_dict = create_adjacency_list(bond_df)
    
    # Check if pair atoms exist in the adjacency dict before filtering
    for atom in pair:
        if atom not in adjacency_dict:
            print(f"[create_adjacency_dict_for_pair] WARNING: atom {atom} not found in bond_df!")
    
    result = {atom: adjacency_dict.get(atom, []) for atom in pair}
   
    return result



def reindex_and_preserve(df, new_index_order):
        # Select rows that are in the new index order
        reindexed_part = df.loc[df.index.intersection(new_index_order)]

        # Select rows that are not in the new index order
        non_reindexed_part = df.loc[~df.index.isin(new_index_order)]

        # Concatenate the two parts
        return pd.concat([reindexed_part, non_reindexed_part])


def mode_share(vibration_dict, atoms, symbols=None):
    """Share of every mode's motion that sits on ``atoms`` (1-based).

    With ``symbols`` only heavy atoms are counted, so hydrogens riding on a ring do not dilute a
    ring mode. Returns an array over the modes. A picker that looks only at the requested atoms
    cannot tell a ring mode from a mode of another ring that barely moves them; this can.
    """
    keys = sorted(vibration_dict, key=lambda k: int(str(k).rsplit("_", 1)[1]))
    numbers = [int(str(k).rsplit("_", 1)[1]) for k in keys]
    weight = np.stack([(np.asarray(vibration_dict[k], float) ** 2).sum(1) for k in keys], axis=1)
    if symbols is not None:
        keep = np.array([symbols[n - 1] != "H" for n in numbers])
    else:
        keep = np.ones(len(numbers), bool)
    wanted = set(int(a) for a in atoms)
    on = np.array([n in wanted for n in numbers])
    total = weight[:, keep].sum(1)
    return np.divide(weight[:, keep & on].sum(1), total, out=np.zeros_like(total), where=total > 0)


def rings_through(bonds_df, start, size):
    """Every ring of ``size`` atoms through ``start`` (1-based), each in ring order from ``start``."""
    G = nx.Graph()
    for _, row in bonds_df.iterrows():
        G.add_edge(int(row.iloc[0]), int(row.iloc[1]))
    start = int(start)
    if start not in G:
        return []
    found = {}

    def walk(path):
        if len(path) == size:
            if start in G[path[-1]]:
                found.setdefault(frozenset(path), path)
            return
        for nb in sorted(G[path[-1]]):
            if nb not in path:
                walk(path + [nb])

    walk([start])
    return sorted(found.values(), key=sorted)


def ring_stretch_pair(info_df, coordinates_array, vibration_dict, bonds_df, symbols, ring,
                      window=(1400.0, 1750.0), min_share=0.6, min_character=0.15):
    """The two highest ring C-C stretching modes of ``ring`` (1-based atoms), for any ring size.

    A mode qualifies when it sits on the ring (heavy-atom share above ``min_share``) and stretches
    the ring's C-C bonds (summed squared bond stretch above ``min_character``). For benzene this
    is the pair near 1650 cm-1; for thiophene, the out-of-phase and in-phase C=C stretches.
    Returns ``(high, low, share_high, share_low)`` or ``None`` when fewer than two modes qualify.
    """
    freq = np.asarray(info_df["Frequency"], float)
    share = mode_share(vibration_dict, ring, symbols)
    coords = np.asarray(coordinates_array, float)
    members = set(int(a) for a in ring)
    bonds = {tuple(sorted((int(r.iloc[0]), int(r.iloc[1])))) for _, r in bonds_df.iterrows()}
    bonds = [(a, b) for a, b in bonds if a in members and b in members and symbols[a - 1] == "C" and symbols[b - 1] == "C"]
    character = np.zeros(len(freq))
    for a, b in bonds:
        unit = coords[b - 1] - coords[a - 1]
        unit = unit / np.linalg.norm(unit)
        rel = np.asarray(vibration_dict[f"vibration_atom_{b}"], float) - np.asarray(vibration_dict[f"vibration_atom_{a}"], float)
        character += (rel @ unit) ** 2
    ok = np.where((freq >= window[0]) & (freq <= window[1]) & (share > min_share) & (character > min_character))[0]
    if len(ok) < 2:
        return None
    hi, lo = sorted(ok[np.argsort(-freq[ok])[:2]], key=lambda k: -freq[k])
    return float(freq[hi]), float(freq[lo]), float(share[hi]), float(share[lo])


def six_rings_through(G, start):
    """Every six-membered ring through ``start``, each as its atoms in ring order from ``start``."""
    found = {}

    def walk(path):
        if len(path) == 6:
            if start in G[path[-1]]:
                found.setdefault(frozenset(path), path)
            return
        for nb in sorted(G[path[-1]]):
            if nb not in path:
                walk(path + [nb])

    walk([start])
    return sorted(found.values(), key=sorted)


def get_benzene_ring_indices(bonds_df, ring_atoms):
    """
    Ring positions relative to the given atom, for the ring-vibration feature.

    ``ring_atoms[0]`` is the primary atom (usually the one carrying the substituent); an
    optional ``ring_atoms[1]`` picks the ring when the primary atom sits on two fused rings.
    With the ring walked in order r0 (primary), r1 ... r5, returns
    ``(r3, r0, r1, r5, r2, r4)``: para and primary, the two ortho atoms, the two meta atoms.
    The caller pairs them as [[r3, r0], [r1, r5], [r2, r4]]; the r0->r3 axis is the reference
    direction, and {r1, r3, r5} / {r0, r2, r4} are the alternating halves of the ring.

    The previous version took the atom order of ``networkx.cycle_basis``, which neither starts
    at the given atom nor follows the ring, so the positions
    could be measured from another atom.
    """
    G = nx.Graph()
    for _, row in bonds_df.iterrows():
        G.add_edge(int(row[0]), int(row[1]))
    start = int(ring_atoms[0])
    if start not in G:
        return None
    rings = six_rings_through(G, start)
    if len(ring_atoms) > 1:
        rings = [r for r in rings if int(ring_atoms[1]) in r]
    if not rings:
        return None
    r = rings[0]
    return (r[3], r[0], r[1], r[5], r[2], r[4])
