import json
import argparse

def shift_2d_index(old_id, old_w, insert_col, num_cols_to_insert):
    """Translates a 1D index into 2D, expands the grid, and returns the new 1D index."""
    x = old_id % old_w
    y = old_id // old_w
    new_w = old_w + num_cols_to_insert
    new_x = x if x < insert_col else x + num_cols_to_insert
    return (y * new_w) + new_x

def inject_columns(json_path, out_path, old_w, insert_col, num_cols):
    with open(json_path, 'r') as f:
        data = json.load(f)

    # 1. Update Anatomy mapping
    for category, nodes in data.get("anatomy", {}).items():
        for name, node_id in nodes.items():
            nodes[name] = shift_2d_index(node_id, old_w, insert_col, num_cols)

    # 2. Update motor groupings
    for group, nodes in data.get("motor_groupings", {}).items():
        data["motor_groupings"][group] = [
            shift_2d_index(nid, old_w, insert_col, num_cols) for nid in nodes
        ]

    # 3. Update Astrocyte Domains (if mapped directly to nodes)
    if "astrocyte_domains" in data:
        new_domains = []
        for domain in data["astrocyte_domains"]:
            new_domains.append([shift_2d_index(nid, old_w, insert_col, num_cols) for nid in domain])
        data["astrocyte_domains"] = new_domains

    # 4. Update the Master Count
    old_h = data["num_neurons"] // old_w
    new_w = old_w + num_cols
    data["num_neurons"] = new_w * old_h

    with open(out_path, 'w') as f:
        json.dump(data, f, indent=4)
    print(f"✅ Widened brain from {old_w}x{old_h} to {new_w}x{old_h}. Wrote to {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_json")
    parser.add_argument("output_json")
    parser.add_argument("--old_width", type=int, default=8)
    parser.add_argument("--insert_col", type=int, default=6)
    parser.add_argument("--cols_to_add", type=int, default=1)
    args = parser.parse_args()

    inject_columns(args.input_json, args.output_json, args.old_width, args.insert_col, args.cols_to_add)
