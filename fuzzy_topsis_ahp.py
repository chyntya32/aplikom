import os
import numpy as np
import pandas as pd

# ---------------------------
# AHP
# ---------------------------
def ahp_weights(matrix):
    n = matrix.shape[0]
    eigvals, eigvecs = np.linalg.eig(matrix)
    max_eigval = np.max(np.real(eigvals))
    max_eigvec = np.real(eigvecs[:, np.argmax(np.real(eigvals))])
    weights = max_eigvec / np.sum(max_eigvec)
    CI = (max_eigval - n) / (n - 1) if n > 1 else 0
    RI_table = {1:0,2:0,3:0.58,4:0.90,5:1.12,6:1.24,7:1.32,8:1.41,9:1.45,10:1.49}
    RI = RI_table.get(n, 1.49)
    CR = CI / RI if RI != 0 else 0
    return weights, max_eigval, CI, CR, RI

# ---------------------------
# Fuzzy distance (triangular)
# ---------------------------
def fuzzy_distance(a, b):
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    return np.sqrt(np.sum((a - b)**2) / 3.0)

# ---------------------------
# Robust helper: normalize names
# ---------------------------
def normalize_name(s):
    return str(s).strip().lower()

# ---------------------------
# Fuzzy TOPSIS with Chen-style normalization + debug
# ---------------------------
def fuzzy_topsis_debug(fuzzy_matrix, weights, crit_types, alt_names, export_folder="debug_export"):
    os.makedirs(export_folder, exist_ok=True)

    # Ensure ordering
    criteria_list = list(fuzzy_matrix.keys())
    n_alt = len(alt_names)
    n_crit = len(criteria_list)

    # --- 1) Normalisasi (Standar Fuzzy TOPSIS) ---
    norm_matrix = {}
    for i, c in enumerate(criteria_list):
        values = np.array(fuzzy_matrix[c], dtype=float)  # shape (n_alt, 3)
        if crit_types[i].strip().lower() == "benefit":
            # Benefit: bagi setiap komponen dengan max komponen masing-masing
            max_vals = np.max(values, axis=0)
            max_vals = np.where(max_vals == 0, 1e-12, max_vals)  # Hindari 0
            norm_matrix[c] = values / max_vals  # Broadcasting: (n_alt,3) / (3,)
        else:  # cost
            # Cost: bagi min komponen dengan setiap komponen
            min_vals = np.min(values, axis=0)
            min_vals = np.where(min_vals == 0, 1e-12, min_vals)
            norm_matrix[c] = min_vals / values  # Broadcasting: (3,) / (n_alt,3)
       
    # export normalization table
    rows = []
    for c, arr in norm_matrix.items():
        for j in range(n_alt):
            rows.append([alt_names[j], c, arr[j,0], arr[j,1], arr[j,2]])
    pd.DataFrame(rows, columns=["Alt","Kriteria","L_norm","M_norm","U_norm"])\
      .to_csv(os.path.join(export_folder, "norm_matrix.csv"), index=False)

    # --- 2) Pembobotan (multiply by crisp weight) ---
    # de-fuzzified weight already provided as crisp floats
    weights = np.array(weights, dtype=float)
    if len(weights) != n_crit:
        raise ValueError("Panjang weights != jumlah kriteria")

    weighted_matrix = {}
    for i, c in enumerate(criteria_list):
        w = float(weights[i])
        weighted_matrix[c] = norm_matrix[c] * w

    # export weighted
    rows = []
    for c, arr in weighted_matrix.items():
        for j in range(n_alt):
            rows.append([alt_names[j], c, arr[j,0], arr[j,1], arr[j,2], float(weights[criteria_list.index(c)])])
    pd.DataFrame(rows, columns=["Alt","Kriteria","L_w","M_w","U_w","Weight"])\
      .to_csv(os.path.join(export_folder, "weighted_matrix.csv"), index=False)

    # --- 3) FPIS & FNIS (different for benefit & cost) ---
    FPIS = {}
    FNIS = {}
    for i, c in enumerate(criteria_list):
        arr = weighted_matrix[c]
        if crit_types[i].strip().lower() == "benefit":
            FPIS[c] = np.max(arr, axis=0)
            FNIS[c] = np.min(arr, axis=0)
        else:
            FPIS[c] = np.min(arr, axis=0)
            FNIS[c] = np.max(arr, axis=0)

    # export fpis/fnis
    rows = []
    for c in criteria_list:
        rows.append([c, FPIS[c][0], FPIS[c][1], FPIS[c][2], FNIS[c][0], FNIS[c][1], FNIS[c][2]])
    pd.DataFrame(rows, columns=["Kriteria","FPIS_L","FPIS_M","FPIS_U","FNIS_L","FNIS_M","FNIS_U"])\
      .to_csv(os.path.join(export_folder, "fpis_fnis.csv"), index=False)

    # --- 4) Distances per kriteria per alternative ---
    dist_plus = {c: np.zeros(n_alt) for c in criteria_list}
    dist_minus = {c: np.zeros(n_alt) for c in criteria_list}
    D_plus = np.zeros(n_alt)
    D_minus = np.zeros(n_alt)

    for c in criteria_list:
        for j in range(n_alt):
            d_p = fuzzy_distance(weighted_matrix[c][j], FPIS[c])
            d_n = fuzzy_distance(weighted_matrix[c][j], FNIS[c])
            dist_plus[c][j] = d_p
            dist_minus[c][j] = d_n
            D_plus[j] += d_p
            D_minus[j] += d_n

    # export distances
    rows = []
    for c in criteria_list:
        for j in range(n_alt):
            rows.append([alt_names[j], c, dist_plus[c][j], dist_minus[c][j]])
    pd.DataFrame(rows, columns=["Alt","Kriteria","d_to_FPIS","d_to_FNIS"])\
      .to_csv(os.path.join(export_folder, "distances.csv"), index=False)

    # --- 5) Closeness coefficient ---
    with np.errstate(divide='ignore', invalid='ignore'):
        CC = D_minus / (D_plus + D_minus)
    CC = np.nan_to_num(CC)

    hasil = pd.DataFrame({"Alt": alt_names, "D_plus": np.round(D_plus,6), "D_minus": np.round(D_minus,6), "CC": np.round(CC,6)})
    hasil = hasil.sort_values("CC", ascending=False).reset_index(drop=True)
    hasil["Rank"] = np.arange(1, len(hasil)+1)

    # --- Print debugging summary to console ---
    print("\n--- DEBUG SUMMARY ---")
    print("Criteria order:", criteria_list)
    print("Crit types (in order):", crit_types)
    print("Weights (in order):", np.round(weights,6).tolist())
    print("\nSample normalized values (first criterion):")
    first = criteria_list[0]
    print(pd.DataFrame(norm_matrix[first], columns=["L_norm","M_norm","U_norm"]).head())
    print("\nFPIS / FNIS (first criterion):", FPIS[first].round(6).tolist(), FNIS[first].round(6).tolist())
    print("Debug CSVs saved in:", os.path.abspath(export_folder))

    return hasil, norm_matrix, weighted_matrix, FPIS, FNIS, dist_plus, dist_minus

# ---------------------------
# Main program (read Excel & run)
# ---------------------------
def main():
    print("Working dir:", os.getcwd())
    file_path = r"C:\Users\Lenovo\OneDrive\Documents\SKRIPSI BISMILAH\data_SPK.xlsx"
    print("Reading:", file_path)

    pairwise_df = pd.read_excel(file_path, sheet_name="Pairwise_AHP", index_col=0)
    fuzzy_df = pd.read_excel(file_path, sheet_name="FUZZY_DATA")
    criteria_df = pd.read_excel(file_path, sheet_name="CRITERIA_INFO")

    # --- AHP weights (de-fuzzified if needed externally) ---
    weights_full, lam, CI, CR, RI = ahp_weights(pairwise_df.values)
    print("\nAHP weights (raw order):")
    for name, w in zip(pairwise_df.columns, weights_full):
        print(f" - {name} = {w:.6f}")
    print(f"AHP CR = {CR:.6f}")

    # --- Build Criteria list from fuzzy_df columns (end with _L) ---
    Criteria = [col[:-2] for col in fuzzy_df.columns if col.endswith("_L")]
    # allow case-insensitive matching when reindexing criteria_df
    crit_index_col = None
    for col in criteria_df.columns:
        if normalize_name(col) == "criteria":
            crit_index_col = col
            break
    type_col = None
    for col in criteria_df.columns:
        if normalize_name(col) == "type":
            type_col = col
            break
    if crit_index_col is None or type_col is None:
        raise ValueError("Sheet CRITERIA_INFO harus memiliki kolom 'Criteria' dan 'Type' (case-insensitive).")

    # reindex criteria_df to match Criteria order
    criteria_df = criteria_df.rename(columns={crit_index_col: "Criteria", type_col: "Type"})
    criteria_df = criteria_df.set_index("Criteria").reindex(Criteria).reset_index()
    crit_types = criteria_df["Type"].astype(str).tolist()

    # --- Build fuzzy matrix dict ---
    fuzzy_matrix = {c: fuzzy_df[[f"{c}_L", f"{c}_M", f"{c}_U"]].values.tolist() for c in Criteria}
    alt_names = fuzzy_df.iloc[:,0].astype(str).tolist()  # assume first column is alt id (e.g. Kode_PUM)

    # --- Map weights from pairwise_df to Criteria robustly (case-insensitive startswith)
    weight_map = {normalize_name(name): w for name, w in zip(pairwise_df.columns, weights_full)}
    weights_ordered = []
    for c in Criteria:
        key = normalize_name(c)
        if key in weight_map:
            weights_ordered.append(weight_map[key])
        else:
            # try prefix match
            matched = None
            for k, w in weight_map.items():
                if k.startswith(key) or key.startswith(k):
                    matched = w
                    break
            if matched is None:
                # fallback uniform small weight
                matched = float(1.0 / len(Criteria))
            weights_ordered.append(matched)
    weights_ordered = np.array(weights_ordered, dtype=float)

    # --- Run fuzzy_topsis_debug ---
    hasil, norm_matrix, weighted_matrix, FPIS, FNIS, dist_plus, dist_minus = fuzzy_topsis_debug(
        fuzzy_matrix, weights_ordered, crit_types, alt_names, export_folder="debug_export"
    )

    print("\n=== FINAL RANKING ===")
    print(hasil.to_string(index=False))

    # save final results
    output_file = "hasil_fuzzy_topsis_debug.xlsx"
    with pd.ExcelWriter(output_file) as writer:
        pairwise_df.to_excel(writer, sheet_name="Pairwise_AHP")
        fuzzy_df.to_excel(writer, sheet_name="FUZZY_DATA", index=False)
        criteria_df.to_excel(writer, sheet_name="CRITERIA_INFO", index=False)
        hasil.to_excel(writer, sheet_name="Hasil", index=False)
    print("Saved:", output_file)

if __name__ == "__main__":
    main()
