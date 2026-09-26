import json
import argparse

def inject_domains(json_path, out_path, target_node_name, domains_to_add):
    print(f"Loading {json_path}...")
    with open(json_path, 'r') as f:
        data = json.load(f)

    # 1. Find the target node ID
    target_node_id = None
    for category, nodes in data.get("anatomy", {}).items():
        if target_node_name in nodes:
            target_node_id = nodes[target_node_name]
            break

    if target_node_id is None:
        print(f"❌ Error: Could not find '{target_node_name}' in the anatomy dictionary.")
        return

    total_new_nodes = sum(len(d) for d in domains_to_add)
    num_new_domains = len(domains_to_add)

    print(f"🎯 Found '{target_node_name}' at Node ID: {target_node_id}")
    print(f"📈 Shifting all nodes >= {target_node_id} by +{total_new_nodes}...")

    # 2. Shift Anatomy mapping
    for category, nodes in data.get("anatomy", {}).items():
        for name, node_id in nodes.items():
            if node_id >= target_node_id:
                nodes[name] = node_id + total_new_nodes

    # 3. Shift Astrocyte Domains
    target_domain_idx = None
    for d_idx, domain in enumerate(data.get("astrocyte_domains", [])):
        if target_node_id in domain:
            target_domain_idx = d_idx
        for i in range(len(domain)):
            if domain[i] >= target_node_id:
                domain[i] += total_new_nodes

    # 4. Insert the new Domains
    if target_domain_idx is None:
        target_domain_idx = len(data["astrocyte_domains"])
        print("⚠️ Warning: Target node not found in domains. Appending to the end.")

    for i, new_domain in enumerate(domains_to_add):
        # Shift the 0-indexed templates up to fill the exact gap we just created
        shifted_new_domain = [n + target_node_id for n in new_domain]
        data["astrocyte_domains"].insert(target_domain_idx + i, shifted_new_domain)
    
    print(f"🧩 Inserted {num_new_domains} new domains starting at domain index {target_domain_idx}.")

    # 5. Shift Neurogenesis Domains (Domain-level indices)
    if "neurogenesis_domains" in data:
        shifted_neuro = []
        for d_idx in data["neurogenesis_domains"]:
            # If the domain comes after our insertion point, shift its index up
            if d_idx >= target_domain_idx:
                shifted_neuro.append(d_idx + num_new_domains)
            else:
                shifted_neuro.append(d_idx)
                
        # Register the new hidden domains for neurogenesis
        for i in range(num_new_domains):
            shifted_neuro.append(target_domain_idx + i)
            
        data["neurogenesis_domains"] = sorted(shifted_neuro)

    # 6. Shift Motor Groupings
    if "motor_groupings" in data:
        for group, nodes in data["motor_groupings"].items():
            for i in range(len(nodes)):
                if nodes[i] >= target_node_id:
                    nodes[i] += total_new_nodes

    # 7. Shift Reflex Sensors
    if "reflex_sensors" in data:
        for i in range(len(data["reflex_sensors"])):
            if data["reflex_sensors"][i] >= target_node_id:
                data["reflex_sensors"][i] += total_new_nodes

    # 8. Shift Protected Nodes
    if "protected_nodes" in data:
        for i in range(len(data["protected_nodes"])):
            if data["protected_nodes"][i] >= target_node_id:
                data["protected_nodes"][i] += total_new_nodes

    # 9. Update the Engine's master neuron count
    data["num_neurons"] += total_new_nodes
    print(f"🧠 Total neurons increased to {data['num_neurons']}")

    # Write out the updated JSON
    with open(out_path, 'w') as f:
        json.dump(data, f, indent=4)
    print(f"✅ Successfully wrote updated blueprint to {out_path}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inject hidden nodes into an Alife species JSON.")
    parser.add_argument("input_json", help="Path to the original JSON file")
    parser.add_argument("output_json", help="Path to save the new JSON file")
    parser.add_argument("--target", default="OUT_L_1", help="Node name to insert prior to")
    args = parser.parse_args()

    # The blueprint of the domains we want to add (0-indexed).
    # The script will automatically add the target_node_id offset to these.
    new_domains_template = [
        [0, 1, 2, 3],
        [4, 5, 6, 7]
    ]
    
    inject_domains(
        json_path=args.input_json,
        out_path=args.output_json,
        target_node_name=args.target,
        domains_to_add=new_domains_template
    )