// # FILE: .\src\Solvers\GPUSolver.jl

module GPUSolver

using LinearAlgebra, Printf
using CUDA
using SparseArrays
using Base.Threads
using Dates 
using ..Element

export solve_system_gpu

const C_RESET   = "\e[0m"
const C_BOLD    = "\e[1m"
const C_CYAN    = "\e[36m"
const C_GREEN   = "\e[32m"
const C_YELLOW  = "\e[33m"

const HISTORY_LOG_FILE = "convergence_history_log.txt"

function dual_log(msg::String)
    print(msg)
    clean_msg = replace(msg, r"\e\[[0-9;]*m" => "")
    try
        open(HISTORY_LOG_FILE, "a") do io; write(io, clean_msg); end
    catch e; @warn "Log write failed: $e"; end
end

function log_section_header(title::String, outer_iter::Any="?")
    width = 80
    s = "\n" * C_CYAN * "="^width * C_RESET * "\n"
    full_title = "$title [Topo Opt Iter: $outer_iter]"
    pad = max(0, (width - length(full_title) - 2) ÷ 2)
    s *= " "^pad * C_BOLD * full_title * C_RESET * "\n"
    s *= C_CYAN * "="^width * C_RESET * "\n"
    dual_log(s)
end

# --- WORKSPACE STRUCT ---
mutable struct CGWorkspace
    is_initialized::Bool
    precision_type::DataType
    
    # Solver Vectors (Size = nNodes * 3)
    r::Any 
    p::Any
    z_Ap::Any 
    x::Any    
    
    # Pruned Topology (Size = nElem)
    conn_gpu::Any       # [nElem x 8] Int32 connectivity
    factors_gpu::Any    # [nElem] Density scaling factors
    Ke_gpu::Any         # [24 x 24] Base stiffness matrix
    
    # Mapping
    map_gpu::Any        # Free DOF -> Full DOF mapping

    CGWorkspace() = new(false, Float32, 
                        nothing, nothing, nothing, nothing,
                        nothing, nothing, nothing, 
                        nothing)
end

const GLOBAL_CG_CACHE = CGWorkspace()

function get_cg_workspace(n_free::Int, n_total_nodes::Int, n_elem::Int, T::DataType)
    ws = GLOBAL_CG_CACHE
    
    # Reallocate if sizes changed (mesh refinement or pruning)
    if !ws.is_initialized || length(ws.r) != n_free || length(ws.factors_gpu) != n_elem
        if ws.is_initialized
            CUDA.unsafe_free!(ws.r); CUDA.unsafe_free!(ws.p); CUDA.unsafe_free!(ws.z_Ap); CUDA.unsafe_free!(ws.x)
            CUDA.unsafe_free!(ws.conn_gpu); CUDA.unsafe_free!(ws.factors_gpu); CUDA.unsafe_free!(ws.Ke_gpu); CUDA.unsafe_free!(ws.map_gpu)
            dual_log("  [GPU Memory] Resizing Workspace...\n")
        end
        
        ws.r = CUDA.zeros(T, n_free)
        ws.p = CUDA.zeros(T, n_free)
        ws.z_Ap = CUDA.zeros(T, n_free) 
        ws.x = CUDA.zeros(T, n_free)
        
        # Topology allocations
        ws.conn_gpu = CUDA.zeros(Int32, n_elem * 8)
        ws.factors_gpu = CUDA.zeros(T, n_elem)
        ws.Ke_gpu = CUDA.zeros(T, 24, 24)
        ws.map_gpu = CUDA.zeros(Int32, n_free) 
        
        ws.precision_type = T
        ws.is_initialized = true
    end
    
    fill!(ws.r, T(0.0)); fill!(ws.p, T(0.0)); fill!(ws.z_Ap, T(0.0)); fill!(ws.x, T(0.0))
    return ws
end

# --- KERNELS ---

# 1. Unstructured Matrix-Vector Product using Atomics
function matvec_unstructured_atomic_kernel!(y_full, x_full, conn, Ke, factors, nElem)
    e = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if e <= nElem
        base_idx = (e - 1) * 8
        n1 = conn[base_idx + 1]; n2 = conn[base_idx + 2]; n3 = conn[base_idx + 3]; n4 = conn[base_idx + 4]
        n5 = conn[base_idx + 5]; n6 = conn[base_idx + 6]; n7 = conn[base_idx + 7]; n8 = conn[base_idx + 8]
        
        x1_idx = (n1-1)*3; x2_idx = (n2-1)*3; x3_idx = (n3-1)*3; x4_idx = (n4-1)*3
        x5_idx = (n5-1)*3; x6_idx = (n6-1)*3; x7_idx = (n7-1)*3; x8_idx = (n8-1)*3

        u_loc_1 = x_full[x1_idx+1]; u_loc_2 = x_full[x1_idx+2]; u_loc_3 = x_full[x1_idx+3]
        u_loc_4 = x_full[x2_idx+1]; u_loc_5 = x_full[x2_idx+2]; u_loc_6 = x_full[x2_idx+3]
        u_loc_7 = x_full[x3_idx+1]; u_loc_8 = x_full[x3_idx+2]; u_loc_9 = x_full[x3_idx+3]
        u_loc_10= x_full[x4_idx+1]; u_loc_11= x_full[x4_idx+2]; u_loc_12= x_full[x4_idx+3]
        u_loc_13= x_full[x5_idx+1]; u_loc_14= x_full[x5_idx+2]; u_loc_15= x_full[x5_idx+3]
        u_loc_16= x_full[x6_idx+1]; u_loc_17= x_full[x6_idx+2]; u_loc_18= x_full[x6_idx+3]
        u_loc_19= x_full[x7_idx+1]; u_loc_20= x_full[x7_idx+2]; u_loc_21= x_full[x7_idx+3]
        u_loc_22= x_full[x8_idx+1]; u_loc_23= x_full[x8_idx+2]; u_loc_24= x_full[x8_idx+3]

        factor = factors[e]

        for i in 1:24
            val = zero(u_loc_1)
            val += Ke[i, 1]*u_loc_1 + Ke[i, 2]*u_loc_2 + Ke[i, 3]*u_loc_3 + Ke[i, 4]*u_loc_4 + Ke[i, 5]*u_loc_5 + Ke[i, 6]*u_loc_6
            val += Ke[i, 7]*u_loc_7 + Ke[i, 8]*u_loc_8 + Ke[i, 9]*u_loc_9 + Ke[i, 10]*u_loc_10 + Ke[i, 11]*u_loc_11 + Ke[i, 12]*u_loc_12
            val += Ke[i, 13]*u_loc_13 + Ke[i, 14]*u_loc_14 + Ke[i, 15]*u_loc_15 + Ke[i, 16]*u_loc_16 + Ke[i, 17]*u_loc_17 + Ke[i, 18]*u_loc_18
            val += Ke[i, 19]*u_loc_19 + Ke[i, 20]*u_loc_20 + Ke[i, 21]*u_loc_21 + Ke[i, 22]*u_loc_22 + Ke[i, 23]*u_loc_23 + Ke[i, 24]*u_loc_24
            
            node_local = (i - 1) ÷ 3
            dof_local = (i - 1) % 3
            
            target_node = (node_local == 0 ? n1 : node_local == 1 ? n2 : node_local == 2 ? n3 : node_local == 3 ? n4 :
                           node_local == 4 ? n5 : node_local == 5 ? n6 : node_local == 6 ? n7 : n8)
            
            target_idx = (target_node - 1) * 3 + dof_local + 1
            
            CUDA.atomic_add!(pointer(y_full, target_idx), val * factor)
        end
    end
    return nothing
end

# 2. Compute Diagonal for Preconditioner using Atomics
function compute_diagonal_atomic_kernel!(diag_vec, conn, Ke_diag, factors, nElem)
    e = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if e <= nElem
        base_idx = (e - 1) * 8
        factor = factors[e]
        
        for i in 1:8
            node = conn[base_idx + i]
            
            k_xx = Ke_diag[(i-1)*3 + 1] * factor
            k_yy = Ke_diag[(i-1)*3 + 2] * factor
            k_zz = Ke_diag[(i-1)*3 + 3] * factor
            
            base_dof = (node - 1) * 3
            
            CUDA.atomic_add!(pointer(diag_vec, base_dof + 1), k_xx)
            CUDA.atomic_add!(pointer(diag_vec, base_dof + 2), k_yy)
            CUDA.atomic_add!(pointer(diag_vec, base_dof + 3), k_zz)
        end
    end
    return nothing
end

# 3. Expand/Contract Kernels
function expand_kernel!(x_full, x_free, map, n_free)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if idx <= n_free
        full_idx = map[idx]
        @inbounds x_full[full_idx] = x_free[idx]
    end
    return nothing
end

function contract_kernel!(y_free, y_full, map, n_free)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if idx <= n_free
        full_idx = map[idx]
        @inbounds y_free[idx] = y_full[full_idx]
    end
    return nothing
end

function jacobi_precond_kernel!(z, r, M_inv, n)
    idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if idx <= n
        @inbounds z[idx] = r[idx] * M_inv[idx]
    end
    return nothing
end

function get_free_dofs(bc_indicator)
    nNodes = size(bc_indicator, 1)
    ndof = nNodes * 3
    constrained = falses(ndof)
    for i in 1:nNodes
        if bc_indicator[i,1] > 0; constrained[3*(i-1)+1] = true; end
        if bc_indicator[i,2] > 0; constrained[3*(i-1)+2] = true; end
        if bc_indicator[i,3] > 0; constrained[3*(i-1)+3] = true; end
    end
    return findall(!, constrained)
end

function gpu_matrix_free_cg_solve(nodes, elements, E, nu, bc, f, density;
                                  max_iter=40000, tol=1e-6, shift_factor=1.0e-4,
                                  min_stiffness_threshold=1.0e-3, u_guess=[], config=Dict())
    
    CUDA.allowscalar(false)
    gpu_profile = get(config, "hardware_profile_applied", "RTX")
    use_double = (gpu_profile == "H200" || gpu_profile == "V100" || gpu_profile == "A100") || get(config, "force_float64", false)
    T = use_double ? Float64 : Float32
    
    outer_iter = get(config, "current_outer_iter", "?")
    
    nNodes = size(nodes, 1)
    nElem = size(elements, 1)
    nDof = nNodes * 3
    
    free_dofs = get_free_dofs(bc)
    n_free = length(free_dofs)
    
    log_section_header("GPU SOLVER - SPARSE ATOMIC ($(T))", outer_iter)
    dual_log(@sprintf("  Active Nodes: %d | Active Elems: %d | Free DOFs: %d\n", nNodes, nElem, n_free))
    dual_log("  Method: Unstructured Matrix-Free (Atomic Scatter)\n")

    ws = get_cg_workspace(n_free, nNodes, nElem, T)
    
    # Upload Geometry
    geom_conf = config["geometry"]
    dx = Float32(get(geom_conf, "dx_computed", 1.0))
    dy = Float32(get(geom_conf, "dy_computed", 1.0))
    dz = Float32(get(geom_conf, "dz_computed", 1.0))
    Ke_base = Element.get_canonical_stiffness(dx, dy, dz, Float32(nu))
    copyto!(ws.Ke_gpu, Matrix{T}(Ke_base))
    
    # Upload Topology
    conn_flat = Int32.(vec(elements')) 
    copyto!(ws.conn_gpu, CuArray(conn_flat))
    fact_vec = Vector{T}(E .* density)
    copyto!(ws.factors_gpu, CuArray(fact_vec))
    copyto!(ws.map_gpu, CuArray(Int32.(free_dofs)))
    
    x_gpu, r_gpu, p_gpu = ws.x, ws.r, ws.p
    Ap_free, z_gpu = ws.z_Ap, ws.z_Ap
    conn_gpu = ws.conn_gpu
    factors_gpu = ws.factors_gpu
    Ke_gpu = ws.Ke_gpu
    map_gpu = ws.map_gpu
    
    b_gpu = CuVector{T}(f[free_dofs])
    
    x_full = CUDA.zeros(T, nDof)
    Ap_full = CUDA.zeros(T, nDof)
    diag_full = CUDA.zeros(T, nDof)
    
    Ke_diag_cpu = diag(Ke_base)
    Ke_diag_gpu = CuArray{T}(Ke_diag_cpu)
    
    @cuda threads=256 blocks=cld(nElem, 256) compute_diagonal_atomic_kernel!(
        diag_full, conn_gpu, Ke_diag_gpu, factors_gpu, nElem
    )
    
    diag_free = CUDA.zeros(T, n_free)
    @cuda threads=256 blocks=cld(n_free, 256) contract_kernel!(diag_free, diag_full, map_gpu, n_free)
    
    max_diag = maximum(diag_free)
    M_inv = CUDA.zeros(T, n_free)
    
    norm_b = norm(b_gpu)
    cur_shift = shift_factor
    solve_ok = false
    best_x = zeros(T, n_free)
    final_rel_res = 0.0
    
    for attempt in 1:3
        real_shift = (attempt == 3) ? 1e-4 * max_diag : cur_shift * max_diag
        dual_log(@sprintf("\n  >>> ATTEMPT %d | Shift: %.1e\n", attempt, real_shift))
        
        if !isempty(u_guess) && attempt == 1
            copyto!(x_gpu, CuVector{T}(u_guess[free_dofs])) 
        end
        if attempt == 3; fill!(x_gpu, T(0.0)); end
        
        M_inv .= T(1.0) ./ (diag_free .+ real_shift)
        
        function apply_A!(y_f, x_f)
            fill!(x_full, T(0.0)) 
            @cuda threads=256 blocks=cld(n_free, 256) expand_kernel!(x_full, x_f, map_gpu, n_free)
            fill!(Ap_full, T(0.0)) 
            @cuda threads=256 blocks=cld(nElem, 256) matvec_unstructured_atomic_kernel!(
                Ap_full, x_full, conn_gpu, Ke_gpu, factors_gpu, nElem
            )
            @cuda threads=256 blocks=cld(n_free, 256) contract_kernel!(y_f, Ap_full, map_gpu, n_free)
        end
        
        apply_A!(Ap_free, x_gpu)
        Ap_free .+= real_shift .* x_gpu
        r_gpu .= b_gpu .- Ap_free
        
        @cuda threads=256 blocks=cld(n_free, 256) jacobi_precond_kernel!(z_gpu, r_gpu, M_inv, n_free)
        p_gpu .= z_gpu
        rz = dot(r_gpu, z_gpu)
        
        t_cg = time()
        best_rel = Inf
        
        dual_log(@sprintf("  %s%8s %12s %12s %10s%s\n", C_BOLD, "Iter", "Res", "RelRes", "Time", C_RESET))
        
        for k in 1:max_iter
            apply_A!(Ap_free, p_gpu)
            Ap_free .+= real_shift .* p_gpu
            
            denom = dot(p_gpu, Ap_free)
            if abs(denom) < 1e-20; break; end
            
            alpha = rz / denom
            x_gpu .+= alpha .* p_gpu
            r_gpu .-= alpha .* Ap_free
            
            if k % 100 == 0 || k == 1
                res = sqrt(dot(r_gpu, r_gpu))
                rel = res / norm_b
                final_rel_res = rel
                
                if rel < best_rel; best_rel = rel; copyto!(best_x, x_gpu); end
                
                color = rel < tol ? C_GREEN : (rel < 0.1 ? C_YELLOW : C_RESET)
                dual_log(@sprintf("  %s%8d %12.4e %12.4e %10.3f%s\n", color, k, res, rel, time() - t_cg, C_RESET))
                
                if rel < tol; solve_ok = true; break; end
                if rel > 1e2 || isnan(rel); break; end
            end
            
            @cuda threads=256 blocks=cld(n_free, 256) jacobi_precond_kernel!(z_gpu, r_gpu, M_inv, n_free)
            rz_new = dot(r_gpu, z_gpu)
            beta = rz_new / rz
            p_gpu .= z_gpu .+ beta .* p_gpu
            rz = rz_new
        end
        
        if solve_ok; break; end
        if best_rel < 0.05
            solve_ok = true
            copyto!(x_gpu, best_x)
            dual_log("  [Adaptive] Stagnated at acceptable level. Accepting.\n")
            break
        end
        cur_shift *= 10.0
    end
    
    # BUG FIX: Expand to Full Vector (on GPU or CPU) before returning
    fill!(x_full, T(0.0))
    @cuda threads=256 blocks=cld(n_free, 256) expand_kernel!(x_full, x_gpu, map_gpu, n_free)
    x_final_full = Array(x_full) 
    
    CUDA.unsafe_free!(x_full); CUDA.unsafe_free!(Ap_full); CUDA.unsafe_free!(diag_full)
    CUDA.unsafe_free!(M_inv); CUDA.unsafe_free!(Ke_diag_gpu)
    
    dual_log(C_CYAN * "-"^80 * C_RESET * "\n")
    return (x_final_full, final_rel_res, "SparseJacobi_GPU")
end

function solve_system_gpu(nodes, elements, E, nu, bc, f, density;
                          max_iter=40000, tol=1e-6, method=:native, solver=:cg, use_precond=true,
                          shift_factor=1.0e-4, min_stiffness_threshold=1.0e-3, u_guess=[], config=Dict())
    if !CUDA.functional()
        error("CUDA not functional!")
    end
    
    return gpu_matrix_free_cg_solve(nodes, elements, E, nu, bc, f, density;
                                    max_iter=max_iter, tol=tol, shift_factor=shift_factor,
                                    min_stiffness_threshold=min_stiffness_threshold,
                                    u_guess=u_guess, config=config)
end

end