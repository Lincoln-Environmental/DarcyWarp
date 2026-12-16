"""Conventional DIS geometry and production faces; no terrain metrics/oracle."""
import numpy as np
from DARCY_WARP_PACKAGE.grid import spacing, cell_area, face_metrics
from DARCY_WARP_PACKAGE.physics.inputs_3d import binary_mask


def layered_geometry(*, z_interfaces, shape, dx, dy, active=None):
    """Validate the physical geometry and allocate safe excluded-cell placeholders.

    :param z_interfaces: Elevation at each layer interface.
    :param shape: Grid dimensions in layer, row, column order.
    :param dx: Column width.
    :param dy: Row width.
    :param active: Optional owning-cell mask for grids with pass-through cells.
    :return: Layer elevations, thicknesses, centers and volumes.
    :raises ValueError: If owning-cell geometry is invalid.
    """
    if len(shape)!=3 or min(shape)<1:
        raise ValueError('Layered geometry requires a nonempty (nz,ny,nx) cell shape')
    z = np.asarray(z_interfaces, dtype=np.float64)
    if z.shape != (shape[0]+1, shape[1], shape[2]) or not np.isfinite(z).all():
        raise ValueError('Finite z_interfaces must have shape (nz+1,ny,nx)')
    dx = spacing(dx, shape[2], "dx")
    dy = spacing(dy, shape[1], "dy")
    with np.errstate(over='ignore', invalid='ignore'):
        thickness = z[:-1]-z[1:]
        if active is not None:
            excluded = np.asarray(active) == 0
            thickness[excluded & ~(np.isfinite(thickness) & (thickness > 0.))] = 1.
        centres = .5*z[:-1]+.5*z[1:]
        volumes = np.asarray(cell_area(dx, dy, shape, np.longdouble) * thickness, dtype=float)
    if not np.isfinite(thickness).all() or np.any(thickness <= 0.):
        raise ValueError('All layered cells require positive finite thickness; pinch-outs are unsupported')
    if not np.isfinite(centres).all() or not np.isfinite(volumes).all() or np.any(volumes <= 0.):
        raise ValueError('Unrepresentable layered centres or volumes')
    return dict(tops=z[:-1].copy(), bottoms=z[1:].copy(), thickness=thickness,
                centre_z=centres, volume=volumes)


def vertical_pass_through_links(*, active, pass_through):
    """Find the owning endpoints of each DIS vertical pass-through connection.

    :param active: Structured mask of cells with equations.
    :param pass_through: Mask of cells with negative IDOMAIN, or None.
    :return: Two arrays of flat upper and lower endpoint indices.
    :raises ValueError: If the masks differ in shape or overlap.
    """
    if pass_through is None:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    active = np.asarray(active, dtype=bool)
    passes = binary_mask(value=pass_through, name='pass_through') != 0
    if passes.shape != active.shape or np.any(active & passes):
        raise ValueError('Pass-through cells must be excluded from the equations on this grid')
    origin = np.full(active.shape[1:], -1, dtype=np.int64)
    column = np.arange(origin.size).reshape(origin.shape)
    upper = []
    lower = []
    for layer, (owned, passing) in enumerate(zip(active, passes, strict=True)):
        current = column + layer * origin.size
        linked = owned & (origin >= 0) & (current - origin > origin.size)
        upper.append(origin[linked])
        lower.append(current[linked])
        origin[owned] = current[owned]
        origin[~owned & ~passing] = -1
    return np.concatenate(upper), np.concatenate(lower)


def build_layered_dis_faces(*, z_interfaces, kx, ky, kz, active, dx, dy, pass_through=None):
    """Build six reciprocal arrays from two owning half-cell resistances.

    Extended exponent range is used only during host-side construction, so
    intermediate K*T products cannot overflow a representable FP64 face.
    These production arrays are independent of the SciPy reference assembly.

    :param z_interfaces: Elevations at the layer interfaces.
    :param kx: Conductivity across column faces.
    :param ky: Conductivity across row faces.
    :param kz: Vertical conductivity.
    :param active: Mask of cells with equations.
    :param dx: Column width.
    :param dy: Row width.
    :param pass_through: Optional mask of excluded cells traversed by vertical connections.
    :return: Six reciprocal face arrays and layer geometry including skipped-cell links.
    :raises ValueError: If material, geometry or derived conductances are invalid.
    """
    active = binary_mask(value=active, name='active')
    shape = active.shape
    geometry = layered_geometry(z_interfaces=z_interfaces, shape=shape, dx=dx, dy=dy,
                                active=active if pass_through is not None else None)
    thickness = geometry['thickness'].astype(np.longdouble)
    faces = [np.zeros(shape, dtype=float) for unused in range(6)]
    for axis, field, p in ((2, kx, 0), (1, ky, 2), (0, kz, 4)):
        conductivity = np.asarray(field, dtype=np.longdouble)
        if conductivity.shape != shape or not np.isfinite(conductivity).all() or np.any(conductivity[np.asarray(active)!=0] <= 0.):
            raise ValueError('Positive finite active Cartesian conductivity required')
        l,u = [slice(None)]*3, [slice(None)]*3
        l[axis],u[axis] = slice(None,-1),slice(1,None); l,u = tuple(l),tuple(u)
        connected = (np.asarray(active)[l]!=0)&(np.asarray(active)[u]!=0)
        kl,kr = conductivity[l][connected],conductivity[u][connected]
        tl,tr = thickness[l][connected],thickness[u][connected]
        dl, dr, width = face_metrics(dx, dy, axis, shape, l, u, connected)
        if axis:
            resistance = .5*dl/(width*kl*tl) + .5*dr/(width*kr*tr)
        else:
            resistance = np.longdouble(.5)*tl/(np.longdouble(width)*kl)+np.longdouble(.5)*tr/(np.longdouble(width)*kr)
        with np.errstate(over='ignore', under='ignore'):
            coefficient = np.asarray(1./resistance, dtype=float)
        if np.any(~np.isfinite(coefficient)) or np.any(coefficient <= 0.):
            raise ValueError('Unrepresentable layered face conductance')
        faces[p][l][connected] = coefficient
        faces[p+1][u][connected] = coefficient
    upper, lower = vertical_pass_through_links(active=active, pass_through=pass_through)
    if upper.size:
        kv = np.asarray(kz, dtype=np.longdouble).ravel()
        height = thickness.ravel()
        resistance = .5 * (height[upper] / kv[upper] + height[lower] / kv[lower])
        area = cell_area(dx, dy, shape, np.longdouble)
        if np.ndim(area):
            area = area.ravel()[upper % area.size]
        coefficient = np.asarray(area / resistance, dtype=float)
        if np.any(~np.isfinite(coefficient)) or np.any(coefficient <= 0.):
            raise ValueError('Unrepresentable pass-through conductance')
        faces[4].ravel()[upper] = coefficient
        faces[5].ravel()[lower] = coefficient
    geometry['vertical_links'] = (upper, lower)
    return tuple(faces),geometry
