// # FILE: .\src\Mesh\MeshRefiner.jl";


module MeshRefiner

using LinearAlgebra
using Printf
using ..Mesh
using ..Helpers

export refine_mesh_and_fields

function estimate_element_memory_cost_bytes(hard_element_limit::Int)
    if hard_element_limit > 500_000_000 
        return 180 
    else
        return 250 
    end
end

function get_safe_element_limit(hard_element_limit::Int)
    free_ram = Float64(Sys.free_memory())
    is_h_series = hard_element_limit > 500_000_000
    
    safety_buffer = if is_h_series
        max(free_ram * 0.05, 4.0 * 1024^3) 
    else
        max(free_ram * 0.15, 6.0 * 1024^3) 
    end
        
    usable_ram = free_ram - safety_buffer

    if usable_ram <= 0
        @warn "[MeshRefiner] System RAM is critically low. Limiting mesh severely."
        return 1_000_000 
    end

    bytes_per_elem = estimate_element_memory_cost_bytes(hard_element_limit)
    max_elements = floor(Int, usable_ram / bytes_per_elem)
    
    return max_elements
end

function refine_mesh_and_fields(nodes::Matrix{Float32}, 
                                elements::Matrix{Int}, 
                                density::Vector{Float32}, 
                                alpha_field::Vector{Float32}, 
                                current_dims::Tuple{Int, Int, Int},
                                target_active_count::Int,
                                domain_bounds::NamedTuple;
                                max_growth_rate::Float64=1.2,
                                hard_element_limit::Int=800_000_000) 

    # ANSI Colors
    C_RESET = "\u001b[0m"
    C_BOLD = "\u001b[1m"
    C_CYAN = "\u001b[36m"
    C_GREEN = "\u001b[32m"
    C_YELLOW = "\u001b[33m"

    println("\n" * C_CYAN * "="^60 * C_RESET)
    println(C_CYAN * C_BOLD * ">>> [MESH REFINER] Evaluating Refinement Strategy" * C_RESET)

    n_total_old = length(density)
    n_active_old = count(d -> d > 0.001f0, density) 
    active_ratio = max(0.0001, n_active_old / n_total_old) 
    
    println("    Current Total Elements:  $(n_total_old)")
    println("    Current Active Elements: $(n_active_old) ($(round(active_ratio*100, digits=2))%)")
    println("    Target Active Limit:     $(target_active_count)")

    ideal_total_from_target = round(Int, (target_active_count / active_ratio) * 0.90)
    rate_limit_elements = round(Int, n_total_old * max_growth_rate)
    ram_limit_elements = get_safe_element_limit(hard_element_limit)

    final_new_total = n_total_old

    if n_active_old >= target_active_count
        println(C_GREEN * "    [OK] Target active count reached. Maintaining mesh resolution." * C_RESET)
        final_new_total = n_total_old 
    else
        limits = [
            ("Target Active Limit", ideal_total_from_target),
            ("Growth Rate Limit", rate_limit_elements),
            ("RAM Limit", ram_limit_elements),
            ("Config Hard Limit", hard_element_limit)
        ]
        
        sort!(limits, by = x -> x[2])
        
        limiting_factor_name = limits[1][1]
        final_new_total = limits[1][2]
        
        println("    Constraint Analysis:")
        for (name, val) in limits
            col = (name == limiting_factor_name) ? C_YELLOW : C_RESET
            println("      - $col$name: $(Base.format_bytes(val * 200)) approx ($val elems)$C_RESET")
        end
        println("    LIMIT APPLIED: $C_YELLOW$limiting_factor_name$C_RESET")
    end

    if final_new_total > hard_element_limit
        final_new_total = hard_element_limit
    end

    if final_new_total < (n_total_old * 1.05)
        println(C_YELLOW * "    [SKIP] Calculated growth too small (< 5%). Skipping." * C_RESET)
        println(C_CYAN * "="^60 * "\n" * C_RESET)
        return nodes, elements, density, alpha_field, current_dims
    end

    println(C_GREEN * C_BOLD * "    >>> EXECUTING REFINEMENT TO: $final_new_total elements" * C_RESET)

    len_x, len_y, len_z = domain_bounds.len_x, domain_bounds.len_y, domain_bounds.len_z
    new_nx, new_ny, new_nz, new_dx, new_dy, new_dz, actual_count = 
        Helpers.calculate_element_distribution(len_x, len_y, len_z, final_new_total)
        
    println("      > Grid: $(new_nx)x$(new_ny)x$(new_nz) = $actual_count")
    println("      > Res:  $(new_dx) x $(new_dy) x $(new_dz)")

    if actual_count > get_safe_element_limit(hard_element_limit)
        println(C_RED * "    [!!!] CRITICAL WARNING: Memory race condition detected. Aborting." * C_RESET)
        return nodes, elements, density, alpha_field, current_dims
    end

    new_nodes, new_elements, new_dims = Mesh.generate_mesh(
        new_nx, new_ny, new_nz; 
        dx=new_dx, dy=new_dy, dz=new_dz
    )
    
    min_pt = domain_bounds.min_pt
    new_nodes[:, 1] .+= min_pt[1]
    new_nodes[:, 2] .+= min_pt[2]
    new_nodes[:, 3] .+= min_pt[3]
    
    println("      > Mapping density and thermal fields...")
    n_new_total = size(new_elements, 1)
    new_density = zeros(Float32, n_new_total)
    new_alpha    = zeros(Float32, n_new_total) 
    
    old_nx = current_dims[1] - 1
    old_ny = current_dims[2] - 1
    old_nz = current_dims[3] - 1
    
    old_dx = len_x / old_nx
    old_dy = len_y / old_ny
    old_dz = len_z / old_nz

    Threads.@threads for e_new in 1:n_new_total
        iz = div(e_new - 1, new_nx * new_ny) + 1
        rem_z = (e_new - 1) % (new_nx * new_ny)
        iy = div(rem_z, new_nx) + 1
        ix = rem_z % new_nx + 1
        
        cx = (ix - 0.5f0) * new_dx
        cy = (iy - 0.5f0) * new_dy
        cz = (iz - 0.5f0) * new_dz
        
        old_ix = clamp(floor(Int, cx / old_dx) + 1, 1, old_nx)
        old_iy = clamp(floor(Int, cy / old_dy) + 1, 1, old_ny)
        old_iz = clamp(floor(Int, cz / old_dz) + 1, 1, old_nz)
        
        old_linear = old_ix + (old_iy - 1)*old_nx + (old_iz - 1)*old_nx*old_ny
        
        new_density[e_new] = density[old_linear]
        new_alpha[e_new]   = alpha_field[old_linear] 
    end
    
    println(C_GREEN * "    [DONE] Refinement Complete." * C_RESET)
    println(C_CYAN * "="^60 * "\n" * C_RESET)

    return new_nodes, new_elements, new_density, new_alpha, new_dims
end

end