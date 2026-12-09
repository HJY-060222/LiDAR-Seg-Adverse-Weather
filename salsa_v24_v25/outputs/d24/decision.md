{
  "part": "方向24 decision",
  "status": "INCONCLUSIVE",
  "reason": "召回带不足或方向22前沿未覆盖，无法等召回比较",
  "recall_band": null,
  "frontier": {
    "0.95x_v2b_recall": {
      "target_val_recall": 0.31340444516547694,
      "frontier_fp_total": {
        "bias": 729.0,
        "gate": 676.0,
        "minpix": 715.0
      }
    },
    "1.00x_v2b_recall": {
      "target_val_recall": 0.32989941596365996,
      "frontier_fp_total": {
        "bias": 808.0,
        "gate": 808.0,
        "minpix": 808.0
      }
    },
    "source_sha256": "df24a6e57a9e514c50251a97a97af31e5a1a4a32468ef2bcbb89f25fb2d63022",
    "unit": "frontier sign_fp_px is 78-frame mean; multiply by 78 to compare with 32-absent-frame integer total"
  },
  "gates": {
    "sign_recall_ge_95pct_v2b": false,
    "blank_fp_le_150": false,
    "global_drop_le_0.005": true,
    "f2_drop_le_0.005": true,
    "strictly_better_than_frontier": false,
    "zero_intervention_not_worse_than_v4_beam": true
  },
  "metrics": {
    "F2": 0.33405941476833156,
    "global": 0.32787403542160215,
    "blank_sign_fp": {
      "class": 19,
      "n_absent_frames": 32,
      "fp_pixels": 619,
      "fp_per_absent_frame": 19.34375,
      "frames_with_fp": 19
    },
    "sign_recall": {
      "gt": 12328,
      "tp": 3734,
      "recall": 0.3028877352368592
    },
    "truck_iou": 0.1620145427738498,
    "per_class_iou": {
      "1": 0.5186473757902329,
      "2": null,
      "3": null,
      "4": 0.14487141296792772,
      "5": 0.0,
      "6": 0.0,
      "7": 0.0,
      "8": 0.0,
      "9": 0.7920904153616967,
      "10": 0.010040411615214765,
      "11": 0.30972879668752845,
      "12": 0.6086204840825087,
      "13": 0.6112322943546141,
      "14": 0.4732002206993611,
      "15": 0.6575900745893863,
      "16": 0.1620145427738498,
      "17": 0.7569476985832602,
      "18": 0.295046832830608,
      "19": 0.23382804183104766
    }
  },
  "threshold": 0.24054461833250024,
  "test_access": "forbidden",
  "code_sha256": {
    "common.py": "950622a559056a28b5f715bc265dbdc666c1df12a6d13da572172873de51c287",
    "d24.py": "4869312614ffffa0e97a4e4fc1a639f23c43698e3e2119f6f134eb5f6f7ecb8e",
    "config.json": "ed35a2f31eba5dd80fb59c86ca229afc9687eac3c07d73384e36cff097d3e62b"
  }
}
