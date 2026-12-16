"""Pinned DIS/NPF writer and physical-flow decoder for Cartesian contract v1."""
from pathlib import Path
import hashlib
import shutil
import subprocess
from time import perf_counter
import numpy as np
from DARCY_WARP_PACKAGE.grid import cell_area
from DARCY_WARP_PACKAGE.validation.json_output import atomic_json
from DARCY_WARP_PACKAGE.validation.npf662_reference import NPF662Reference,save_npf662_case
from DARCY_WARP_PACKAGE.validation.npf662_metrics import stable_rms,stable_sum
from DARCY_WARP_PACKAGE.validation.head_checks import finite_diagnostics


MF6_VERSION = "mf6: 6.6.2 05/12/2025"
MF6_BUILDS = {
    "21efe1534afd1d9f19227938ff70cca4b2f216d326f7d73073b4d8ebe1ed7176": "historical-local-6.6.2",
    # Official MODFLOW-ORG/modflow6 release 6.6.2, Linux executable from
    # mf6.6.2_linux.zip; measured independently during the 2026-11-02 audit.
    "9acdb07cae589555355b5d25b5ec1a7af7a0127ff95339ee14971ec7df6641ab": "official-linux-6.6.2",
}


def validate_mf6_identity(*, version: str, checksum: str) -> str:
    """Accept only a recorded build of the exact reference version."""
    if version != MF6_VERSION or checksum not in MF6_BUILDS:
        raise ValueError(
            "Native executable differs from the pinned MF6 contract: "
            f"version={version!r}, sha256={checksum}. "
            "Use a documented build; a matching version string alone is insufficient."
        )
    return MF6_BUILDS[checksum]


def pinned_native_executable(*, executable, expected_sha256=None):
    """Resolve the executable and check its digest before invoking it."""
    path = Path(executable).expanduser()
    if not path.is_file() and not path.is_absolute() and path.parent == Path("."):
        candidate = shutil.which(str(path))
        if candidate is not None:
            path = Path(candidate)
    path = path.resolve(strict=True)
    if not path.is_file():
        raise FileNotFoundError(f"Pinned local MF6 unavailable: {path}")
    with path.open("rb") as binary:
        checksum = hashlib.file_digest(binary, "sha256").hexdigest()
    if checksum not in MF6_BUILDS or (expected_sha256 is not None and checksum != expected_sha256):
        raise ValueError(f"Native executable differs from the pinned MF6 contract: sha256={checksum}")
    version = subprocess.check_output([str(path), "-v"], text=True).strip()
    build = validate_mf6_identity(version=version, checksum=checksum)
    return path, version, checksum, build


def ghb_stress_period_data(*, case):
    """Map independent cell conductance/head inputs into MF6 row ordering."""
    if case.ghb_conductance is None:
        return []
    conductance = np.broadcast_to(case.ghb_conductance, case.active.shape)
    boundary_head = np.broadcast_to(case.ghb_head, case.active.shape)
    ny = case.active.shape[1]
    return [((int(k), ny-1-int(j), int(i)), float(boundary_head[k,j,i]), float(conductance[k,j,i]))
        for k,j,i in np.argwhere(conductance > 0.)]


def decode_list_budget(*, budget, mapping, shape, text, kstpkper=None):
    """Read signed native package inflow into the canonical grid."""
    result = np.zeros(shape=shape, dtype=np.float64)
    names = {name.decode().strip() for name in budget.get_unique_record_names()}
    if text in names:
        records = budget.get_data(text=text, kstpkper=kstpkper)[-1]
        np.add.at(result.ravel(), mapping[records['node'].astype(int)-1], records['q'])
    return result


def decode_ghb_budget(*, budget, mapping, shape, kstpkper=None):
    return decode_list_budget(budget=budget, mapping=mapping, shape=shape, text='GHB', kstpkper=kstpkper)


def native_chd_flow_valid(*, case, reference, flow, chd, prescribed=None):
    """Check each native CHD rate against all incident native face flows."""
    fixed = (case.fixed if prescribed is None else prescribed).ravel() != 0
    left, right = reference.left, reference.right
    count = fixed.size
    exchange = np.bincount(left, weights=flow, minlength=count) - np.bincount(right, weights=flow, minlength=count)
    magnitude = (np.bincount(left, weights=np.abs(flow), minlength=count)
                 + np.bincount(right, weights=np.abs(flow), minlength=count))
    limit = np.maximum(1e-14, 32. * np.finfo(float).eps * magnitude)
    expected = np.where(fixed, exchange, 0.0)
    return bool(np.all(np.isfinite(chd)) and np.all(np.abs(chd.ravel() - expected) <= limit))


def run_reference_mf6(*,case,directory,executable,prescribed_state=None,head_tolerance_m=1e-14,
                      native_solver_options=None,timeout_seconds=600,source_package='wel',
                      replace_native_solver_options=False):
    import flopy
    from flopy.mf6.utils.binarygrid_util import MfGrdFile
    reference=NPF662Reference(case=case)
    if prescribed_state is not None and (reference.drn_csr is not None or reference.riv_csr is not None):
        raise ValueError('All-CHD prescribed-state probes do not support simultaneous DRN/RIV packages')
    if source_package not in ('wel','rch'):raise ValueError('source_package must be wel or rch')
    if source_package=='rch' and (np.any(case.source[1:]!=0.) or np.any(case.source<0.) or np.any(case.source[case.fixed!=0]!=0.)):
        raise ValueError('Explicit fixed-top RCH mapping requires nonnegative source only in free top cells')
    if prescribed_state is not None:
        supplied=np.asarray(prescribed_state)
        if supplied.shape!=case.active.shape or not np.isfinite(supplied[case.active!=0]).all():
            raise ValueError('Supplied native head must be finite on the active canonical grid')
        if np.any((case.active!=0)&(case.cell_types!=0)&(supplied<case.bottoms)):
            raise ValueError('Supplied all-CHD state is below a convertible bottom; do not retype cells to force native evaluation')
    if not np.isfinite(head_tolerance_m) or head_tolerance_m<=0.:raise ValueError('Positive finite native head-change tolerance required')
    newton=bool(np.any(case.cell_types[case.active!=0]))
    executable, version, checksum, build_identity = pinned_native_executable(executable=executable)
    directory.mkdir(parents=True,exist_ok=False)
    nz,ny,nx=case.active.shape
    reverse=(slice(None),slice(None,None,-1),slice(None))
    values=case.values if prescribed_state is None else np.asarray(prescribed_state)
    fixed=case.fixed.astype(bool) if prescribed_state is None else case.active.astype(bool)
    save_npf662_case(case=case,path=directory/'canonical_inputs.npz')
    if prescribed_state is not None:np.savez_compressed(directory/'supplied_verification_head.npz',head=prescribed_state)
    sim=flopy.mf6.MFSimulation(sim_name='npf662',sim_ws=str(directory),exe_name=str(executable),verbosity_level=0)
    sim.simulation_data.float_precision=17;sim.simulation_data.float_characters=25
    flopy.mf6.ModflowTdis(sim,time_units='DAYS',nper=1,perioddata=[(1.,1,1.)])
    ims_options=dict(complexity='COMPLEX',print_option='ALL',outer_maximum=2000,
        outer_dvclose=head_tolerance_m,inner_maximum=2000,inner_dvclose=head_tolerance_m,rcloserecord=[1e-14,'STRICT'],
        linear_acceleration='BICGSTAB' if newton else 'CG',under_relaxation='DBD',relaxation_factor=.97,
        preconditioner_drop_tolerance=0.,
        scaling_method='DIAGONAL',
        preconditioner_levels=100,
        csv_outer_output_filerecord='outer.csv',csv_inner_output_filerecord='inner.csv')
    if native_solver_options is not None:
        if replace_native_solver_options:
            ims_options = dict(native_solver_options)
        else:
            ims_options.update(native_solver_options)
    flopy.mf6.ModflowIms(sim,**ims_options)
    gwf=flopy.mf6.ModflowGwf(sim,modelname='npf662',save_flows=True,newtonoptions='UNDER_RELAXATION' if newton else None)
    flopy.mf6.ModflowGwfdis(gwf,length_units='METERS',nlay=nz,nrow=ny,ncol=nx,
        delr=case.dx,delc=case.dy[::-1] if np.ndim(case.dy) else case.dy,top=case.tops[0,::-1,:],
        botm=case.bottoms[reverse],
        idomain=case.active[reverse].astype(int))
    flopy.mf6.ModflowGwfic(gwf,strt=(case.initial if prescribed_state is None else values)[reverse])
    flopy.mf6.ModflowGwfnpf(gwf,icelltype=case.cell_types[reverse],k=case.kx[reverse],k22=case.ky[reverse],k33=case.kz[reverse],
        angle1=0.,angle2=0.,angle3=0.,xt3doptions=None,save_flows=True,save_saturation=True,
        perched=False,thickstrt=False,cvoptions=None,rewet_record=None)
    bc=[];sources=[]
    for k,j,i in np.argwhere(case.active!=0):
        cell=(int(k),ny-1-int(j),int(i))
        if fixed[k,j,i]:bc.append((cell,float(values[k,j,i])))
        elif case.source[k,j,i]!=0:sources.append((cell,float(case.source[k,j,i])))
    if bc:flopy.mf6.ModflowGwfchd(gwf,stress_period_data=bc,save_flows=True)
    ghb = ghb_stress_period_data(case=case)
    if ghb:flopy.mf6.ModflowGwfghb(gwf,stress_period_data=ghb,save_flows=True)
    if reference.drn_csr is not None:
        drn = [((int(cell[0]), ny - 1 - int(cell[1]), int(cell[2])),
            float(elevation), float(conductance)) for cell, conductance, elevation in zip(
                reference.drn_csr.cells, reference.drn_csr.conductance,
                reference.drn_csr.first_level)]
        flopy.mf6.ModflowGwfdrn(gwf, pname='DRN', stress_period_data=drn, save_flows=True)
    if reference.riv_csr is not None:
        riv = [((int(cell[0]), ny - 1 - int(cell[1]), int(cell[2])),
            float(stage), float(conductance), float(bottom))
            for cell, conductance, stage, bottom in zip(reference.riv_csr.cells,
                reference.riv_csr.conductance, reference.riv_csr.second_level,
                reference.riv_csr.third_level)]
        flopy.mf6.ModflowGwfriv(gwf, pname='RIV', stress_period_data=riv, save_flows=True)
    if sources:
        if source_package=='wel':
            flopy.mf6.ModflowGwfwel(gwf,pname='SOURCE',stress_period_data=sources,auto_flow_reduce=None,save_flows=True)
        else:
            recharge=case.source[0]/cell_area(case.dx, case.dy, case.active.shape)
            flopy.mf6.ModflowGwfrcha(gwf,pname='RECHARGE',readasarrays=True,fixed_cell=True,
                irch=np.zeros((ny,nx),dtype=int),recharge=recharge[::-1,:],save_flows=True)
    flopy.mf6.ModflowGwfoc(gwf,head_filerecord='npf662.hds',budget_filerecord='npf662.cbc',
        saverecord=[('HEAD','ALL'),('BUDGET','ALL')],printrecord=[('BUDGET','ALL')])
    sim.write_simulation(silent=True)
    start=perf_counter()
    try:
        run=subprocess.run([str(executable)],cwd=directory,capture_output=True,text=True,check=False,timeout=timeout_seconds)
        (directory/'stdout.log').write_text(run.stdout+run.stderr)
        native=run.returncode==0 and 'Normal termination of simulation' in run.stdout
        returncode=run.returncode;reason='native_converged' if native else 'native_failure_or_interrupted'
    except subprocess.TimeoutExpired as error:
        (directory/'stdout.log').write_bytes(error.stdout or b'')
        native=False;returncode=None;reason='wall_timeout'
    result=dict(native_success=native,returncode=returncode,stop_reason=reason,seconds=perf_counter()-start,
        input_hash=case.digest(),mf6_version=version,mf6_sha256=checksum,mf6_build_identity=build_identity,
        native_solver_options=ims_options,timeout_seconds=timeout_seconds,source_package=source_package,
        contract=case.contract+('_Newton' if newton else '_confined'),geometry=case.geometry,supplied_state_verification=prescribed_state is not None,
        settings=dict(xt3d=False,icelltype=case.cell_types.tolist(),newton=newton,linear_acceleration=ims_options['linear_acceleration'],variablecv=False,perched=False,thickstrt=False,rewet=False,
            steady=True,outer_dvclose_m=ims_options['outer_dvclose'],inner_dvclose_m=ims_options['inner_dvclose'],
            inner_rclose_m3_day=ims_options['rcloserecord'][0],scaling_method=ims_options['scaling_method'],
            preconditioner_levels=ims_options.get('preconditioner_levels'),
            preconditioner_drop_tolerance=ims_options.get('preconditioner_drop_tolerance'),
            relaxation_factor=ims_options.get('relaxation_factor')))
    paths=[directory/name for name in ('npf662.hds','npf662.cbc','npf662.dis.grb')]
    if not native or not all(path.is_file() and path.stat().st_size>0 for path in paths):
        result['independent_conservation'] = False
        if native:
            result['stop_reason'] = 'native_missing_output'
        atomic_json(path=directory/'summary.json',value=result)
        return None,result,None
    raw=flopy.utils.HeadFile(str(directory/'npf662.hds'),precision='double').get_data()[reverse].copy()
    grid=MfGrdFile(str(directory/'npf662.dis.grb'),verbose=False)
    ia,ja=grid.ia,grid.ja
    budget=flopy.utils.CellBudgetFile(str(directory/'npf662.cbc'),precision='double')
    flow=budget.get_data(text='FLOW-JA-FACE')[-1].ravel()
    n=case.active.size
    active_mf6=case.active[reverse].ravel()!=0
    if len(ia)!=n+1 or len(ja)!=flow.size or not np.array_equal(np.diff(ia)>0,active_mf6):
        raise ValueError('Native full-user-grid connectivity mismatch')
    mapping=np.arange(n).reshape(case.active.shape)[reverse].ravel()
    edges={};reciprocity=0.
    for node in range(n):
        for p in range(ia[node]+1,ia[node+1]):
            other=int(ja[p]);a=int(mapping[node]);b=int(mapping[other])
            key=(min(a,b),max(a,b));q=-float(flow[p]) if a<b else float(flow[p])
            if key in edges:reciprocity=max(reciprocity,abs(edges[key]-q))
            edges[key]=q
    expected_edges={(int(a),int(b)) for a,b in zip(reference.left,reference.right)}
    if set(edges)!=expected_edges:
        raise ValueError('Native connectivity differs from canonical same-layer/no-pass-through DIS adjacency')
    flux=np.array([edges[(int(a),int(b))] for a,b in zip(reference.left,reference.right)])
    realised=np.zeros(n)
    if sources:
        source_text='WEL' if source_package=='wel' else 'RCHA'
        package_name='SOURCE' if source_package=='wel' else 'RECHARGE'
        for record in budget.get_data(text=source_text,paknam2=package_name)[-1]:
            realised[mapping[int(record['node'])-1]]+=float(record['q'])
    expected=np.where(case.active.astype(bool)&~fixed,case.source,0.)
    source_error=float(np.max(np.abs(realised.reshape(case.active.shape)-expected)))
    # RCHA multiplies recharge by cell area. Allow FP64 arithmetic roundoff
    # at each cell's own source scale, while retaining the absolute floor.
    source_tolerance=np.maximum(1e-14,8.*np.finfo(float).eps*np.maximum(
        np.abs(expected),np.abs(realised.reshape(case.active.shape))))
    source_allocation_valid=bool(np.all(np.isfinite(realised)) and np.all(
        np.abs(realised.reshape(case.active.shape)-expected)<=source_tolerance))
    checks,fields=reference.evaluate(head=raw)
    native_sat=np.full(n,np.nan)
    for record in budget.get_data(text='DATA-SAT')[-1]:native_sat[mapping[int(record['node'])-1]]=float(record['sat'])
    native_sat=native_sat.reshape(case.active.shape)
    saturation_error=float(np.max(np.abs((native_sat-fields['saturation'])[case.active!=0])))
    ghb_native=decode_ghb_budget(budget=budget,mapping=mapping,shape=case.active.shape)
    ghb_error=float(np.max(np.abs(ghb_native+fields['ghb_outflow'])))
    ghb_tolerance=np.maximum(1e-14,16.*np.finfo(float).eps*np.maximum(
        np.abs(ghb_native),np.abs(reference.ghb_conductance*raw)+np.abs(reference.ghb_conductance*reference.ghb_head)))
    ghb_valid=bool(np.all(np.isfinite(ghb_native)) and np.all(np.abs(ghb_native+fields['ghb_outflow'])<=ghb_tolerance))
    drn_native = decode_list_budget(budget=budget, mapping=mapping, shape=case.active.shape, text='DRN')
    riv_native = decode_list_budget(budget=budget, mapping=mapping, shape=case.active.shape, text='RIV')
    drn_error = float(np.max(np.abs(drn_native + fields['drn_outflow'])))
    riv_error = float(np.max(np.abs(riv_native + fields['riv_outflow'])))
    drn_scale = np.maximum(np.abs(drn_native), np.abs(fields['drn_outflow']))
    riv_scale = np.maximum(np.abs(riv_native), np.abs(fields['riv_outflow']))
    drn_valid = bool(np.all(np.isfinite(drn_native)) and np.all(
        np.abs(drn_native + fields['drn_outflow']) <= np.maximum(1.e-14, 32.*np.finfo(float).eps*drn_scale)))
    riv_valid = bool(np.all(np.isfinite(riv_native)) and np.all(
        np.abs(riv_native + fields['riv_outflow']) <= np.maximum(1.e-14, 32.*np.finfo(float).eps*riv_scale)))
    chd_native = decode_list_budget(budget=budget, mapping=mapping, shape=case.active.shape, text='CHD')
    chd_valid = native_chd_flow_valid(case=case, reference=reference, flow=flux, chd=chd_native, prescribed=fixed)
    # A prescribed-state probe measures faces with all active cells held at
    # the supplied heads. Apply canonical forcing when reconstructing those
    # original rows, since the probe has no native source package.
    row_source = case.source if prescribed_state is not None else realised.reshape(case.active.shape)
    physical=np.where(reference.free,row_source+ghb_native+drn_native+riv_native-
        (reference.incidence@flux).reshape(case.active.shape),0.)
    native_l1=stable_sum(values=np.abs(physical[reference.free]))
    native_relative=native_l1/max(checks['gross_throughput'],np.finfo(float).tiny)
    native_rms=stable_rms(values=physical[reference.free])
    if prescribed_state is not None:
        if not np.array_equal(raw[case.active!=0],values[case.active!=0]):raise ValueError('Supplied-head verification advanced a head')
        checks['independent_accepted']=False  # A constitutive check is not a root solve.
    result.update(independent=checks,source_allocation_max_error=source_error,reciprocity_max=reciprocity,saturation_max_error=saturation_error,
        ghb_flux_max_error=ghb_error,ghb_law_valid=ghb_valid,
        drn_flux_max_error=drn_error,drn_law_valid=drn_valid,
        riv_flux_max_error=riv_error,riv_law_valid=riv_valid,chd_budget_valid=chd_valid,
        source_allocation_valid=source_allocation_valid,source_allocation_max_tolerance=float(np.max(source_tolerance)),
        native_flux_residual_rms=native_rms,native_flux_residual_relative=native_relative,
        independent_conservation=bool(native and source_allocation_valid and ghb_valid and drn_valid and riv_valid and checks['input_valid'] and
            checks['boundary_condition_valid'] and checks['physical_metrics_valid'] and
            np.all(np.isfinite([native_rms,native_relative])) and (native_rms<=1e-12 or native_relative<=1e-8)))
    fields.update(raw_head=raw,native_saturation=native_sat,active=case.active,flux_native=flux,
        native_residual=physical,source_realised=realised.reshape(case.active.shape),node_to_user=mapping,
        ghb_native_inflow=ghb_native,drn_native_inflow=drn_native,riv_native_inflow=riv_native,
        chd_native_inflow=chd_native)
    np.savez_compressed(directory/'result.npz',**fields,head=raw)
    atomic_json(path=directory/'summary.json',value=finite_diagnostics(value=result))
    budget.close()
    return raw,result,fields
