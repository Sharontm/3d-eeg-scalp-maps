
using GLMakie
using FileIO
using MeshIO
using GeometryBasics
using LinearAlgebra
using Statistics
using TOML
using Printf

GLMakie.activate!(inline=false)

# ==============================================
# 1. READ FSAVERAGE ANATOMICAL FIDUCIALS
# ==============================================

read_be_int(io) =
    Int(reinterpret(Int32, ntoh(read(io, UInt32))))

read_be_float(io) =
    Float64(reinterpret(Float32, ntoh(read(io, UInt32))))

function read_mri_fiducials(path)
    fid = Dict{String, Vector{Float64}}()
    frame = nothing

    open(path, "r") do io
        while Base.position(io) + 16 <= filesize(path)
            kind = read_be_int(io)
            typ = read_be_int(io)
            sz = read_be_int(io)
            next = read_be_int(io)

            sz >= 0 || error("Invalid FIF tag size")
            payload = IOBuffer(read(io, sz))

            if kind == 3506 && typ == 3 && sz == 4
                frame = read_be_int(payload)

            elseif kind == 213 && typ == 33 && sz == 20
                point_kind = read_be_int(payload)
                ident = read_be_int(payload)

                # FIF coordinates are stored in meters
                point = 1000.0 .* [
                    read_be_float(payload) for _ in 1:3
                ]

                if point_kind == 1 && ident in (1, 2, 3)
                    name = Dict(
                        1 => "LPA",
                        2 => "NAS",
                        3 => "RPA"
                    )[ident]

                    fid[name] = point
                end
            end

            next == -1 && break
            next > 0 && seek(io, next)
        end
    end

    frame == 5 || error("Expected MRI coordinates")
    all(haskey(fid, n) for n in ("NAS", "LPA", "RPA")) ||
        error("Missing anatomical fiducials")

    return fid
end

# ==============================================
# 2. LOAD REFINED REGISTRATION AND HEAD MESH
# ==============================================

function run_fiducial_validation()

    root = @__DIR__

    stl_path = joinpath(
        root, "head_model", "realistic_head.stl"
    )

    reg_path = joinpath(
        root, "registration_scalp_refined.toml"
    )

    fid_path = joinpath(
        root, "bem", "fsaverage-fiducials.fif"
    )

    for path in (stl_path, reg_path, fid_path)
        isfile(path) || error("Missing file: $path")
    end

    ref = read_mri_fiducials(fid_path)

    println("\n=== FSAVERAGE FIDUCIALS (mm) ===")
    for name in ("NAS", "LPA", "RPA")
        println(name, ": ", round.(ref[name]; digits=2))
    end

    saved = TOML.parsefile(reg_path)
    rows = saved["affine_4x4_rows"]

    A = [
        Float64(rows[i][j])
        for i in 1:4, j in 1:4
    ]

    mesh = FileIO.load(stl_path)
    raw_vertices = collect(coordinates(mesh))

    # Transform sculpted-head vertices into
    # fsaverage MRI coordinates (millimeters)
    aligned = Matrix{Float64}(
        undef, 3, length(raw_vertices)
    )

    for (i, p) in enumerate(raw_vertices)
        original = Float64[p[1], p[2], p[3]]

        aligned[:, i] =
            A[1:3, 1:3] * original + A[1:3, 4]
    end

    aligned_mesh = GeometryBasics.Mesh(
        [
            Point3f(aligned[:, i]...)
            for i in axes(aligned, 2)
        ],
        faces(mesh)
    )

    # ==============================================
    # 3. INTERACTIVE LANDMARK VIEWER
    # ==============================================

    fig = Figure(size=(1180, 860))

    ax = Axis3(
        fig[1, 1],
        title="Anatomical Landmark Validation",
        aspect=:data,
        viewmode=:fit,
        azimuth=pi/2,
        elevation=0.2
    )

    head_plot = mesh!(
        ax, aligned_mesh,
        color=RGBf(0.76, 0.78, 0.81),
        shading=true
    )

    hidedecorations!(ax)
    hidespines!(ax)

    selected = Dict{String, Vector{Float64}}()
    active_landmark = Ref("")

    selected_points = Observable(Point3f[])

    scatter!(
        ax, selected_points,
        color=:orange,
        markersize=20,
        strokecolor=:black,
        strokewidth=1
    )

    reference_plot = scatter!(
        ax,
        [Point3f(ref[n]...) for n in ("NAS", "LPA", "RPA")],
        color=:limegreen,
        markersize=16,
        visible=false
    )

    message = Observable(
        "Choose a landmark, then click its location on the head."
    )

    Label(
        fig[3, 1], message,
        fontsize=14,
        tellwidth=false
    )

    # ==============================================
    # 4. LANDMARK SELECTION BUTTONS
    # ==============================================

    controls = fig[2, 1] = GridLayout()

    names = [
        ("NAS", "Pick Nasion"),
        ("LPA", "Pick LPA"),
        ("RPA", "Pick RPA"),
        ("INI", "Pick Inion (optional)")
    ]

    for (j, (name, caption)) in enumerate(names)

        btn = controls[1, j] =
            Button(fig, label=caption)

        on(btn.clicks) do _
            active_landmark[] = name
            message[] = "Click $name on the grey mesh."
        end
    end

    # Show reference fiducials for visual comparison
    toggle_btn = controls[1, 5] =
        Button(fig, label="Show/Hide Reference")

    on(toggle_btn.clicks) do _
        reference_plot.visible[] =
            !reference_plot.visible[]
    end

    # ==============================================
    # 5. CAPTURE LANDMARK CLICKS
    # ==============================================

    on(events(fig).mousebutton, priority=2) do event

        if event.button == Mouse.left &&
           event.action == Mouse.press &&
           active_landmark[] != ""

            plot, index = pick(fig)

            if plot !== head_plot ||
               !(1 <= index <= size(aligned, 2))

                message[] = "Click directly on the grey head mesh."
                return Consume(false)
            end

            name = active_landmark[]
            p = copy(aligned[:, index])

            selected[name] = p
            active_landmark[] = ""

            selected_points[] = [
                Point3f(selected[n]...)
                for n in ("NAS", "LPA", "RPA", "INI")
                if haskey(selected, n)
            ]

            if haskey(ref, name)
                distance = norm(p - ref[name])

                message[] = @sprintf(
                    "%s selected. Landmark residual: %.2f mm",
                    name, distance
                )

                @printf(
                    "%s: residual = %.2f mm\n",
                    name, distance
                )
            else
                message[] = "Optional inion selected."
            end

            return Consume(true)
        end

        return Consume(false)
    end

    # ==============================================
    # 6. SAVE VALIDATION RESULTS
    # ==============================================

    save_btn = controls[3, 3] =
        Button(fig, label="Save Landmark Check")

    on(save_btn.clicks) do _

        required = ("NAS", "LPA", "RPA")

        if !all(haskey(selected, n) for n in required)
            message[] = "Please select NAS, LPA and RPA first."
            return
        end

        errors = [
            norm(selected[n] - ref[n])
            for n in required
        ]

        rms = sqrt(mean(abs2, errors))

        path = joinpath(
            root, "sculpt_fiducials_DIAGNOSTIC.csv"
        )

        open(path, "w") do io

            println(
                io,
                "label,sculpt_x_mm,sculpt_y_mm,sculpt_z_mm," *
                "reference_x_mm,reference_y_mm,reference_z_mm,residual_mm"
            )

            for name in ("NAS", "LPA", "RPA", "INI")

                haskey(selected, name) || continue

                p = selected[name]

                if haskey(ref, name)
                    q = ref[name]
                    @printf(
                        io,
                        "%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
                        name, p..., q..., norm(p-q)
                    )
                else
                    @printf(
                        io, "%s,%.6f,%.6f,%.6f,,,,\n",
                        name, p...
                    )
                end
            end
        end

        @printf(
            "\nFiducial RMS residual: %.2f mm\n",
            rms
        )

        println("Saved: ", path)

        message[] = @sprintf(
            "Saved! Fiducial RMS: %.2f mm (diagnostic only)",
            rms
        )
    end

    # ==============================================
    # 7. CAMERA BUTTONS
    # ==============================================

    views = [
        ("Front", pi/2, 0.15),
        ("Side", 0.0, 0.15),
        ("Back", -pi/2, 0.15),
        ("Top", pi/2, pi/2 - 0.01)
    ]

    for (j, (name, az, el)) in enumerate(views)

        col = j == 4 ? 5 : j
        btn = controls[2, col] =
            Button(fig, label=name)

        on(btn.clicks) do _
            ax.azimuth[] = az
            ax.elevation[] = el
        end
    end

    display(GLMakie.Screen(), fig)
end

run_fiducial_validation()
