# // # FILE: .\src\Core\Stress.jl

module Stress 

using LinearAlgebra 
using Base.Threads
using CUDA
using Printf
using ..Element 

export compute_stress_field 

function compute_element_stress(element_nodes::Array{Float32,2}, 
                                element_disp::Array{Float32,1}, 
                                E::Float32, nu::Float32) 
    D = Element.material_matrix(E, nu) 
    xi, eta, zeta = 0.0f0, 0.0f0, 0.0f0
    _, dN_dxi = Element.shape_functions(xi, eta, zeta) 
    J = transpose(dN_dxi)*element_nodes 
    detJ = det(J) 
    if detJ <= 0.0f0; detJ = 1.0f0; end 
    invJ = inv(J) 
    dN_dx = dN_dxi * transpose(invJ) 

    B = zeros(Float32, 6, 24) 
    for i in 1:8 
        idx = 3*(i-1)+1 
        dN_i = dN_dx[i, :] 
        B[1, idx]    = dN_i[1]; B[2, idx+1] = dN_i[2]; B[3, idx+2] = dN_i[3] 
        B[4, idx]    = dN_i[2]; B[4, idx+1] = dN_i[1] 
        B[5, idx+1] = dN_i[3]; B[5, idx+2] = dN_i[2] 
        B[6, idx]    = dN_i[3]; B[6, idx+2] = dN_i[1] 
    end 

    strain = B * element_disp 
    stress_voigt = D * strain 

    σ = zeros(Float32, 3, 3) 
    σ[1,1] = stress_voigt[1]; σ[2,2] = stress_voigt[2]; σ[3,3] = stress_voigt[3]    
    σ[1,2] = stress_voigt[4]; σ[2,1] = stress_voigt[4]    
    σ[2,3] = stress_voigt[5]; σ[3,2] = stress_voigt[5]    
    σ[1,3] = stress_voigt[6]; σ[3,1] = stress_voigt[6]    
    return σ 
end 

function compute_principal_data(σ::Matrix{Float32}) 
    F = eigen(σ)
    perm = sortperm(F.values, rev=true)
    principal_stresses = F.values[perm]
    principal_vectors  = F.vectors[:, perm]
    max_dir = principal_vectors[:, 1]

    σxx, σyy, σzz = σ[1,1], σ[2,2], σ[3,3]
    σxy, σyz, σxz = σ[1,2], σ[2,3], σ[1,3]
    vm = sqrt(0.5f0 * ((σxx-σyy)^2 + (σyy-σzz)^2 + (σzz-σxx)^2) + 3.0f0*(σxy^2 + σyz^2 + σxz^2))  

    return principal_stresses, vm, max_dir
end 

@inline function eigen3x3_device(s11, s22, s33, s12, s23, s13)
    # Jacobi Iteration for 3x3 Symmetric Matrix
    v11, v12, v13 = 1.0f0, 0.0f0, 0.0f0
    v21, v22, v23 = 0.0f0, 1.0f0, 0.0f0
    v31, v32, v33 = 0.0f0, 0.0f0, 1.0f0
    
    @fastmath for iter in 1:12
        a12 = abs(s12); a23 = abs(s23); a13 = abs(s13)
        if max(a12, a23, a13) < 1.0e-9; break; end
        
        # 1-2 Rotation
        h = s12; g = 100.0f0 * abs(h)
        if abs(s11) + g != abs(s11) || abs(s22) + g != abs(s22)
            theta = 0.5f0 * (s22 - s11) / h
            t = 1.0f0 / (abs(theta) + sqrt(theta^2 + 1.0f0))
            if theta < 0.0f0; t = -t; end
            c = 1.0f0 / sqrt(t^2 + 1.0f0); s = t * c; tau = s / (1.0f0 + c)
            s11 -= t * s12; s22 += t * s12; s12 = 0.0f0
            tmp = s13; s13 -= s * (s23 + tau * s13); s23 += s * (tmp - tau * s23)
            tmp = v11; v11 -= s * (v12 + tau * v11); v12 += s * (tmp - tau * v12)
            tmp = v21; v21 -= s * (v22 + tau * v21); v22 += s * (tmp - tau * v22)
            tmp = v31; v31 -= s * (v32 + tau * v31); v32 += s * (tmp - tau * v32)
        end

        # 1-3 Rotation
        h = s13; g = 100.0f0 * abs(h)
        if abs(s11) + g != abs(s11) || abs(s33) + g != abs(s33)
            theta = 0.5f0 * (s33 - s11) / h
            t = 1.0f0 / (abs(theta) + sqrt(theta^2 + 1.0f0))
            if theta < 0.0f0; t = -t; end
            c = 1.0f0 / sqrt(t^2 + 1.0f0); s = t * c; tau = s / (1.0f0 + c)
            s11 -= t * s13; s33 += t * s13; s13 = 0.0f0
            tmp = s12; s12 -= s * (s23 + tau * s12); s23 += s * (tmp - tau * s23)
            tmp = v11; v11 -= s * (v13 + tau * v11); v13 += s * (tmp - tau * v13)
            tmp = v21; v21 -= s * (v23 + tau * v21); v23 += s * (tmp - tau * v23)
            tmp = v31; v31 -= s * (v33 + tau * v31); v33 += s * (tmp - tau * v33)
        end

        # 2-3 Rotation
        h = s23; g = 100.0f0 * abs(h)
        if abs(s22) + g != abs(s22) || abs(s33) + g != abs(s33)
            theta = 0.5f0 * (s33 - s22) / h
            t = 1.0f0 / (abs(theta) + sqrt(theta^2 + 1.0f0))
            if theta < 0.0f0; t = -t; end
            c = 1.0f0 / sqrt(t^2 + 1.0f0); s = t * c; tau = s / (1.0f0 + c)
            s22 -= t * s23; s33 += t * s23; s23 = 0.0f0
            tmp = s12; s12 -= s * (s13 + tau * s12); s13 += s * (tmp - tau * s13)
            tmp = v12; v12 -= s * (v13 + tau * v12); v13 += s * (tmp - tau * v13)
            tmp = v22; v22 -= s * (v23 + tau * v22); v23 += s * (tmp - tau * v23)
            tmp = v32; v32 -= s * (v33 + tau * v32); v33 += s * (tmp - tau * v33)
        end
    end
    
    # Sort eigenvalues (Bubble sort for 3 elements)
    if s11 < s22; t=s11; s11=s22; s22=t; t=v11; v11=v12; v12=t; t=v21; v21=v22; v22=t; t=v31; v31=v32; v32=t; end
    if s22 < s33; t=s22; s22=s33; s33=t; t=v12; v12=v13; v13=t; t=v22; v22=v23; v23=t; t=v32; v32=v33; v33=t; end
    if s11 < s22; t=s11; s11=s22; s22=t; t=v11; v11=v12; v12=t; t=v21; v21=v22; v22=t; t=v31; v31=v32; v32=t; end
    
    return s11, s22, s33, v11, v21, v31
end

function stress_kernel!(principal_field, vonmises_field, voigt_field, l1_norm_field, dir_field,
                        nodes, elements, U, density, E, nu, nElem, save_voigt)
    e = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if e > nElem; return; end

    dens = density[e]
    
    # -------------------------------------------------------------------------
    # OPTIMIZATION: Early Exit for Void Elements
    # -------------------------------------------------------------------------
    @fastmath if dens < 1.0e-6
        @inbounds begin
            principal_field[1, e] = 0.0f0
            principal_field[2, e] = 0.0f0
            principal_field[3, e] = 0.0f0
            vonmises_field[e] = 0.0f0
            l1_norm_field[e] = 0.0f0
            dir_field[1, e] = 0.0f0
            dir_field[2, e] = 0.0f0
            dir_field[3, e] = 0.0f0
            if save_voigt
                voigt_field[1,e]=0; voigt_field[2,e]=0; voigt_field[3,e]=0
                voigt_field[4,e]=0; voigt_field[5,e]=0; voigt_field[6,e]=0
            end
        end
        return
    end
    
    E_loc = @fastmath E * dens
    
    # -------------------------------------------------------------------------
    # OPTIMIZATION: @fastmath Jacobian
    # -------------------------------------------------------------------------
    j11, j12, j13 = 0.0f0, 0.0f0, 0.0f0
    j21, j22, j23 = 0.0f0, 0.0f0, 0.0f0
    j31, j32, j33 = 0.0f0, 0.0f0, 0.0f0
    
    xis  = (-1.0f0,  1.0f0,  1.0f0, -1.0f0, -1.0f0,  1.0f0,  1.0f0, -1.0f0)
    etas = (-1.0f0, -1.0f0,  1.0f0,  1.0f0, -1.0f0, -1.0f0,  1.0f0,  1.0f0)
    zets = (-1.0f0, -1.0f0, -1.0f0, -1.0f0,  1.0f0,  1.0f0,  1.0f0,  1.0f0)
    
    @inbounds for i in 1:8
        nid = elements[e, i]
        nx = nodes[nid, 1]; ny = nodes[nid, 2]; nz = nodes[nid, 3]
        
        j11 += xis[i] * nx; j12 += xis[i] * ny; j13 += xis[i] * nz
        j21 += etas[i] * nx; j22 += etas[i] * ny; j23 += etas[i] * nz
        j31 += zets[i] * nx; j32 += zets[i] * ny; j33 += zets[i] * nz
    end
    
    @fastmath begin
        j11 *= 0.125f0; j12 *= 0.125f0; j13 *= 0.125f0
        j21 *= 0.125f0; j22 *= 0.125f0; j23 *= 0.125f0
        j31 *= 0.125f0; j32 *= 0.125f0; j33 *= 0.125f0
        
        detJ = j11*(j22*j33 - j23*j32) - j12*(j21*j33 - j23*j31) + j13*(j21*j32 - j22*j31)
        if detJ <= 1.0e-12; detJ = 1.0f0; end
        invDet = 1.0f0 / detJ
        
        Jinv11 =  (j22*j33 - j23*j32) * invDet; Jinv12 = -(j12*j33 - j13*j32) * invDet; Jinv13 =  (j12*j23 - j13*j22) * invDet
        Jinv21 = -(j21*j33 - j23*j31) * invDet; Jinv22 =  (j11*j33 - j13*j31) * invDet; Jinv23 = -(j11*j23 - j13*j21) * invDet
        Jinv31 =  (j21*j32 - j22*j31) * invDet; Jinv32 = -(j11*j32 - j12*j31) * invDet; Jinv33 =  (j11*j22 - j12*j21) * invDet
    end

    eps_xx, eps_yy, eps_zz = 0.0f0, 0.0f0, 0.0f0
    gam_xy, gam_yz, gam_xz = 0.0f0, 0.0f0, 0.0f0
    
    @inbounds for i in 1:8
        nid = elements[e, i]
        base = 3*(nid-1)
        ux = U[base+1]; uy = U[base+2]; uz = U[base+3]
        
        dN_dxi  = xis[i] * 0.125f0
        dN_deta = etas[i] * 0.125f0
        dN_dzet = zets[i] * 0.125f0
        
        dN_dx = dN_dxi*Jinv11 + dN_deta*Jinv21 + dN_dzet*Jinv31
        dN_dy = dN_dxi*Jinv12 + dN_deta*Jinv22 + dN_dzet*Jinv32
        dN_dz = dN_dxi*Jinv13 + dN_deta*Jinv23 + dN_dzet*Jinv33
        
        eps_xx += dN_dx * ux
        eps_yy += dN_dy * uy
        eps_zz += dN_dz * uz
        gam_xy += dN_dy * ux + dN_dx * uy
        gam_yz += dN_dz * uy + dN_dy * uz
        gam_xz += dN_dz * ux + dN_dx * uz
    end
    
    @fastmath begin
        fact = E_loc / ((1.0f0 + nu) * (1.0f0 - 2.0f0 * nu))
        c1 = (1.0f0 - nu) * fact
        c2 = nu * fact
        c3 = (0.5f0 - nu) * fact 
        
        sig_xx = c1*eps_xx + c2*eps_yy + c2*eps_zz
        sig_yy = c2*eps_xx + c1*eps_yy + c2*eps_zz
        sig_zz = c2*eps_xx + c2*eps_yy + c1*eps_zz
        sig_xy = c3 * gam_xy 
        sig_yz = c3 * gam_yz
        sig_xz = c3 * gam_xz
    end
    
    if save_voigt
        @inbounds begin
            voigt_field[1, e] = sig_xx
            voigt_field[2, e] = sig_yy
            voigt_field[3, e] = sig_zz
            voigt_field[4, e] = sig_xy
            voigt_field[5, e] = sig_yz
            voigt_field[6, e] = sig_xz
        end
    end
    
    vm_sq = 0.5f0 * ((sig_xx-sig_yy)^2 + (sig_yy-sig_zz)^2 + (sig_zz-sig_xx)^2) + 3.0f0 * (sig_xy^2 + sig_yz^2 + sig_xz^2)
    vm = sqrt(max(0.0f0, vm_sq))
    @inbounds vonmises_field[e] = vm
    
    s11, s22, s33, v1x, v1y, v1z = eigen3x3_device(sig_xx, sig_yy, sig_zz, sig_xy, sig_yz, sig_xz)
    
    @inbounds begin
        principal_field[1, e] = s11
        principal_field[2, e] = s22
        principal_field[3, e] = s33
        
        dir_field[1, e] = v1x
        dir_field[2, e] = v1y
        dir_field[3, e] = v1z
        
        l1_norm_field[e] = abs(s11) + abs(s22) + abs(s33)
    end
    return nothing
end

function compute_stress_field(nodes::Matrix{Float32}, elements::Matrix{Int}, 
                              U::Vector{Float32}, E::Float32, nu::Float32, 
                              density::Vector{Float32}; return_voigt::Bool=true) 
    nElem = size(elements, 1) 
    
    principal_field      = zeros(Float32, 3, nElem) 
    vonmises_field       = zeros(Float32, nElem) 
    l1_stress_norm_field = zeros(Float32, nElem)  
    principal_dir_field  = zeros(Float32, 3, nElem)

    full_stress_voigt = return_voigt ? zeros(Float32, 6, nElem) : zeros(Float32, 0, 0)

    if CUDA.functional()
        nodes_gpu    = CuArray(nodes)
        elements_gpu = CuArray(Int32.(elements)) 
        U_gpu        = CuArray(U)
        density_gpu  = CuArray(density)
        
        principal_gpu = CUDA.zeros(Float32, 3, nElem)
        vonmises_gpu  = CUDA.zeros(Float32, nElem)
        l1_gpu        = CUDA.zeros(Float32, nElem)
        dir_gpu       = CUDA.zeros(Float32, 3, nElem)
        voigt_gpu     = return_voigt ? CUDA.zeros(Float32, 6, nElem) : CUDA.zeros(Float32, 1, 1)
        
        threads = 256
        blocks = cld(nElem, threads)
        
        @cuda threads=threads blocks=blocks stress_kernel!(
            principal_gpu, vonmises_gpu, voigt_gpu, l1_gpu, dir_gpu,
            nodes_gpu, elements_gpu, U_gpu, density_gpu, E, nu, nElem, return_voigt
        )
        CUDA.synchronize()
        
        copyto!(principal_field, principal_gpu)
        copyto!(vonmises_field, vonmises_gpu)
        copyto!(l1_stress_norm_field, l1_gpu)
        copyto!(principal_dir_field, dir_gpu)
        
        if return_voigt
            copyto!(full_stress_voigt, voigt_gpu)
        end
        
        CUDA.unsafe_free!(nodes_gpu); CUDA.unsafe_free!(elements_gpu)
        CUDA.unsafe_free!(U_gpu); CUDA.unsafe_free!(density_gpu)
        CUDA.unsafe_free!(principal_gpu); CUDA.unsafe_free!(vonmises_gpu)
        CUDA.unsafe_free!(voigt_gpu); CUDA.unsafe_free!(l1_gpu); CUDA.unsafe_free!(dir_gpu)
        
        return principal_field, vonmises_field, full_stress_voigt, l1_stress_norm_field, principal_dir_field
    end

    Threads.@threads for e in 1:nElem 
        if density[e] > 1e-6
            conn = elements[e, :] 
            element_nodes = nodes[conn, :] 
            
            element_disp = zeros(Float32, 24) 
            for i in 1:8 
                base_idx = 3*(conn[i]-1)
                element_disp[3*(i-1)+1] = U[base_idx+1]
                element_disp[3*(i-1)+2] = U[base_idx+2]
                element_disp[3*(i-1)+3] = U[base_idx+3]
            end 

            E_local = E * density[e] 
            σ = compute_element_stress(element_nodes, element_disp, E_local, nu) 
            (principal, vm, max_dir) = compute_principal_data(σ) 
        
            l1_norm = abs(principal[1]) + abs(principal[2]) + abs(principal[3]) 
                
            principal_field[:, e] = principal 
            vonmises_field[e]     = vm 
            l1_stress_norm_field[e] = l1_norm  
            principal_dir_field[:, e] = max_dir

            if return_voigt
                full_stress_voigt[:, e] .= (σ[1,1], σ[2,2], σ[3,3], σ[1,2], σ[2,3], σ[1,3]) 
            end
        end
    end 
    return principal_field, vonmises_field, full_stress_voigt, l1_stress_norm_field, principal_dir_field
end 
 
end