"""
ERPProcessing.jl

Small, dependency-free helpers that pull specific slices (a waveform, a
single voltage, a scalp map) out of a loaded `DataLoader.ERPDataset`.
Keeping this logic separate from the plotting code makes it easy to see
exactly which numbers come straight out of the ERP CORE file.
"""
module ERPProcessing

using ..DataLoader: ERPDataset

export time_index_for, waveform_for, scalp_values_at, voltage_at,
       electrode_index

"Index of the sample whose time is closest to `t_ms`."
time_index_for(d::ERPDataset, t_ms::Real) = argmin(abs.(d.times .- t_ms))

"Index of a channel label, or `nothing` if the dataset doesn't contain it."
electrode_index(d::ERPDataset, label::AbstractString) = findfirst(==(label), d.labels)

"""
    waveform_for(d, label, condition)

Full voltage-vs-time waveform (μV) for one electrode and one condition
index (1-based, into `d.condition_names`). `condition` may also be a
`Tuple{Int,Int}` to request the difference wave `cond[1] - cond[2]`.
"""
function waveform_for(d::ERPDataset, label::AbstractString, condition)
    ch = electrode_index(d, label)
    ch === nothing && error("Unknown electrode label $(repr(label))")
    return _waveform_for_channel(d, ch, condition)
end

function _waveform_for_channel(d::ERPDataset, ch::Integer, condition::Integer)
    return vec(d.bindata[ch, :, condition])
end

function _waveform_for_channel(d::ERPDataset, ch::Integer, condition::Tuple{Int,Int})
    a, b = condition
    return vec(d.bindata[ch, :, a]) .- vec(d.bindata[ch, :, b])
end

"""
    scalp_values_at(d, time_idx, condition)

Voltage (μV) for every scalp channel at one time sample, for one
condition index or a `(cond_a, cond_b)` difference-wave pair.
"""
function scalp_values_at(d::ERPDataset, time_idx::Integer, condition::Integer)
    return Float64.(vec(d.bindata[:, time_idx, condition]))
end

function scalp_values_at(d::ERPDataset, time_idx::Integer, condition::Tuple{Int,Int})
    a, b = condition
    return Float64.(vec(d.bindata[:, time_idx, a]) .- vec(d.bindata[:, time_idx, b]))
end

"Single voltage value (μV) for one electrode, one time sample, one condition."
function voltage_at(d::ERPDataset, label::AbstractString, time_idx::Integer, condition)
    ch = electrode_index(d, label)
    ch === nothing && error("Unknown electrode label $(repr(label))")
    return _voltage_at_channel(d, ch, time_idx, condition)
end

_voltage_at_channel(d::ERPDataset, ch::Integer, time_idx::Integer, condition::Integer) =
    Float64(d.bindata[ch, time_idx, condition])

function _voltage_at_channel(d::ERPDataset, ch::Integer, time_idx::Integer, condition::Tuple{Int,Int})
    a, b = condition
    return Float64(d.bindata[ch, time_idx, a] - d.bindata[ch, time_idx, b])
end

end # module
