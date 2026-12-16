! Reader oracle for rustFEP: run Q's own, unmodified topology reader
! (topo.f90, QGPU c783d270) and write every parsed field canonically.
!
! Usage: reader_dump top <topology> <output>
!        reader_dump fep <topology> <fep file> <output>
!
! The fep mode follows md.f90::get_fep up to and including qatom_load_fep:
! qatom_load_atoms, Q-atom number checks, topology charges copied into qcrg,
! a zeroed sc_lookup, then qatom_load_fep. The later topology edits in
! get_fep are not part of reading.
!
! Canonical form (rustFEP's reader writes the same, see docs/readers.md):
!   "status ok" or "status fail" first; on success one "name value..." line
!   per scalar or array element. Integers in decimal; real(8) as 16 and
!   default REAL as 8 upper-case hexadecimal digits of their bit pattern;
!   strings between '|' with trailing blanks removed.
module dump_util
  implicit none
  integer, parameter :: out = 21
contains
  subroutine wint(name, v)
    character(*), intent(in) :: name
    integer, intent(in) :: v
    write(out, '(a,1x,i0)') name, v
  end subroutine wint
  function h8(v) result(s)
    real(8), intent(in) :: v
    character(16) :: s
    write(s, '(z16.16)') transfer(v, 0_8)
  end function h8
  function h4(v) result(s)
    real(4), intent(in) :: v
    character(8) :: s
    write(s, '(z8.8)') transfer(v, 0_4)
  end function h4
  subroutine wstr(name, v)
    character(*), intent(in) :: name, v
    write(out, '(a,1x,a,a,a)') name, '|', trim(v), '|'
  end subroutine wstr
  function lg(v) result(s)
    logical, intent(in) :: v
    character(1) :: s
    s = merge('T', 'F', v)
  end function lg
end module dump_util

program reader_dump
  use dump_util
  use sizes
  use misc
  use topo
  use qatom
  use prmfile
  implicit none
  character(len=4096) :: mode, path, outpath, fep_path
  integer :: i, j, k

  call get_command_argument(1, mode)
  call get_command_argument(2, path)
  if (trim(mode) == 'fep') then
    call get_command_argument(3, fep_path)
    call get_command_argument(4, outpath)
  else if (trim(mode) == 'top') then
    call get_command_argument(3, outpath)
  else
    stop 'unknown mode'
  end if
  open(out, file=trim(outpath), status='replace', action='write')
  if (trim(mode) == 'fep') then
    call fep_mode
    close(out)
    stop
  end if

  if (.not. topo_load(trim(path), require_version=4.15)) then
    write(out, '(a)') 'status fail'
    close(out)
    stop
  end if
  write(out, '(a)') 'status ok'
  write(out, '(a,1x,a)') 'version', h4(version)
  call wstr('title', title)
  call wstr('date', creation_date)
  call wstr('pdb_file', pdb_file)
  call wstr('lib_files', lib_files)
  call wstr('forcefield', forcefield)
  call wstr('prm_file', prm_file)
  call wint('ff_type', ff_type)
  call wint('nat_pro', nat_pro)
  call wint('nat_solute', nat_solute)
  do i = 1, 3*nat_pro
    write(out, '(a,1x,a)') 'xtop', h8(xtop(i))
  end do
  do i = 1, nat_pro
    write(out, '(a,1x,i0)') 'iac', iac(i)
  end do
  call wint('nbonds', nbonds)
  call wint('nbonds_solute', nbonds_solute)
  do i = 1, nbonds
    write(out, '(a,3(1x,i0))') 'bnd', bnd(i)%i, bnd(i)%j, bnd(i)%cod
  end do
  call wint('nbndcod', nbndcod)
  do i = 1, nbndcod
    write(out, '(a,2(1x,a),1x,a,a,a)') 'bondlib', h8(bondlib(i)%fk), h8(bondlib(i)%bnd0), &
      '|', trim(sybyl_bond_type(i)), '|'
  end do
  call wint('nangles', nangles)
  call wint('nangles_solute', nangles_solute)
  do i = 1, nangles
    write(out, '(a,4(1x,i0))') 'ang', ang(i)%i, ang(i)%j, ang(i)%k, ang(i)%cod
  end do
  call wint('nangcod', nangcod)
  do i = 1, nangcod
    write(out, '(a,4(1x,a))') 'anglib', h8(anglib(i)%fk), h8(anglib(i)%ang0), &
      h8(anglib(i)%ureyfk), h8(anglib(i)%ureyr0)
  end do
  call wint('ntors', ntors)
  call wint('ntors_solute', ntors_solute)
  do i = 1, ntors
    write(out, '(a,5(1x,i0))') 'tor', tor(i)%i, tor(i)%j, tor(i)%k, tor(i)%l, tor(i)%cod
  end do
  call wint('ntorcod', ntorcod)
  do i = 1, ntorcod
    write(out, '(a,4(1x,a))') 'torlib', h4(torlib(i)%fk), h4(torlib(i)%rmult), &
      h4(torlib(i)%deltor), h4(torlib(i)%paths)
  end do
  call wint('nimps', nimps)
  call wint('nimps_solute', nimps_solute)
  do i = 1, nimps
    write(out, '(a,5(1x,i0))') 'imp', imp(i)%i, imp(i)%j, imp(i)%k, imp(i)%l, imp(i)%cod
  end do
  call wint('nimpcod', nimpcod)
  call wint('imp_type', imp_type)
  do i = 1, nimpcod
    write(out, '(a,2(1x,a))') 'implib', h4(implib(i)%fk), h4(implib(i)%imp0)
  end do
  do i = 1, nat_pro
    write(out, '(a,1x,a)') 'crg', h4(crg(i))
  end do
  call wint('ncgp', ncgp)
  call wint('ncgp_solute', ncgp_solute)
  call wint('iuse_switch_atom', iuse_switch_atom)
  k = 0
  do i = 1, ncgp
    write(out, '(a,3(1x,i0))') 'cgp', cgp(i)%iswitch, cgp(i)%first, cgp(i)%last
    k = max(k, cgp(i)%last)
  end do
  do i = 1, k
    write(out, '(a,1x,i0)') 'cgpatom', cgpatom(i)
  end do
  call wint('natyps', natyps)
  call wint('ivdw_rule', ivdw_rule)
  write(out, '(a,1x,a)') 'el14_scale', h8(el14_scale)
  write(out, '(a,1x,a)') 'coulomb_constant', h8(coulomb_constant)
  do i = 1, natyps
    write(out, '(a,7(1x,a))') 'iaclib', h8(iaclib(i)%mass), (h8(iaclib(i)%avdw(j)), j = 1, nljtyp), &
      (h8(iaclib(i)%bvdw(j)), j = 1, nljtyp)
  end do
  call wint('nlj2', nlj2)
  do i = 1, nlj2
    write(out, '(a,2(1x,i0))') 'lj2', lj2(i)%i, lj2(i)%j
  end do
  do i = 1, nat_pro
    write(out, '(a,1x,a)') 'heavy', lg(heavy(i))
  end do
  call wint('n14nbrs', n14nbrs)
  do i = 1, nat_solute
    write(out, '(a,1x,25a1)') 'list14', (lg(list14(j, i)), j = 1, max_nbr_range)
  end do
  call wint('n14long', n14long)
  do i = 1, n14long
    write(out, '(a,2(1x,i0))') 'list14long', list14long(1, i), list14long(2, i)
  end do
  call wint('nexnbrs', nexnbrs)
  do i = 1, nat_solute
    write(out, '(a,1x,25a1)') 'listex', (lg(listex(j, i)), j = 1, max_nbr_range)
  end do
  call wint('nexlong', nexlong)
  do i = 1, nexlong
    write(out, '(a,2(1x,i0))') 'listexlong', listexlong(1, i), listexlong(2, i)
  end do
  call wint('nres', nres)
  call wint('nres_solute', nres_solute)
  do i = 1, nres
    write(out, '(a,1x,i0,1x,a,a,a)') 'res', res(i)%start, '|', trim(res(i)%name), '|'
  end do
  call wint('nmol', nmol)
  do i = 1, nmol
    write(out, '(a,1x,i0)') 'istart_mol', istart_mol(i)
  end do
  do i = 1, natyps
    write(out, '(a,1x,a,a,a,1x,a,a,a)') 'atom_type', '|', trim(tac(i)), '|', &
      '|', trim(sybyl_atom_type(i)), '|'
  end do
  call wint('solvent_type', solvent_type)
  write(out, '(a,1x,a)') 'use_pbc', lg(use_pbc)
  if (use_pbc) then
    write(out, '(a,3(1x,a))') 'boxlength', (h8(boxlength(i)), i = 1, 3)
    write(out, '(a,3(1x,a))') 'boxcenter', (h8(boxcenter(i)), i = 1, 3)
  else
    write(out, '(a,1x,a)') 'rexcl_o', h8(rexcl_o)
    if (version < 5.01) write(out, '(a,1x,a)') 'rexcl_i', h8(rexcl_i)
    write(out, '(a,1x,a)') 'rwat', h8(rwat)
    write(out, '(a,3(1x,a))') 'xpcent', (h8(xpcent(i)), i = 1, 3)
    write(out, '(a,3(1x,a))') 'xwcent', (h8(xwcent(i)), i = 1, 3)
    call wint('nexats', nexats)
    call wint('nexwat', nexwat)
    do i = 1, nat_pro
      write(out, '(a,1x,a)') 'excl', lg(excl(i))
    end do
  end if
  close(out)

contains

  subroutine fail(state)
    character(*), intent(in) :: state
    write(out, '(a,1x,a)') 'status', state
    close(out)
    stop
  end subroutine fail

  subroutine fep_mode
    integer :: s, nl
    logical :: has_softcore
    character(len=80) :: text
    if (.not. topo_load(trim(path), require_version=4.15)) call fail('topfail')
    call qatom_startup
    if (.not. qatom_load_atoms(trim(fep_path))) call fail('fail')
    do i = 1, nqat
      if (iqseq(i) > 0 .and. iqseq(i) <= nat_solute) then
      else if (iqseq(i) == 0) then
      else
        call fail('fail')
      end if
    end do
    allocate(qcrg(nqat, nstates))
    do i = 1, nqat
      do j = 1, nstates
        qcrg(i, j) = crg(iqseq(i))
      end do
    end do
    allocate(sc_lookup(nqat, natyps+nqat, nstates))
    sc_lookup(:,:,:) = 0.0
    if (.not. qatom_load_fep(trim(fep_path))) call fail('fail')
    has_softcore = .false.
    ! prm_open_section(section, file) does not reload a file it last opened,
    ! so reload explicitly before looking for [softcore].
    if (use_new_fep_format) then
      if (prm_open(trim(fep_path))) has_softcore = prm_open_section('softcore')
    end if
    call prm_close

    write(out, '(a)') 'status ok'
    write(out, '(a,1x,a)') 'new_format', lg(use_new_fep_format)
    call wint('nstates', nstates)
    call wint('nqat', nqat)
    call wint('offset', offset)
    do i = 1, nqat
      write(out, '(a,1x,i0)') 'iqseq', iqseq(i)
    end do
    if (use_new_fep_format) write(out, '(a,1x,a)') 'qq_use_library_charges', lg(qq_use_library_charges)
    write(out, '(a,1x,a)') 'softcore_use_max_potential', lg(softcore_use_max_potential)
    if (use_pbc .and. use_new_fep_format) call wint('qswitch', qswitch)
    do i = 1, nqat
      write(out, '(a,10(1x,a))') 'qcrg', (h4(qcrg(i, s)), s = 1, nstates)
    end do
    write(out, '(a,1x,a)') 'qvdw_flag', lg(qvdw_flag)
    if (qvdw_flag) then
      do i = 1, nqat
        write(out, '(a,10(1x,i0))') 'qiac', (qiac(i, s), s = 1, nstates)
      end do
    end if
    call wint('nqlib', nqlib)
    do i = 1, nqlib
      text = ''
      if (use_new_fep_format) text = qtac(i)
      write(out, '(a,1x,a,a,a,7(1x,a))') 'qatom_type', '|', trim(text), '|', h8(qmass(i)), &
        (h8(qavdw(i, k)), k = 1, nljtyp), (h8(qbvdw(i, k)), k = 1, nljtyp)
    end do
    call wint('nqexpnb', nqexpnb)
    do i = 1, nqexpnb
      write(out, '(a,2(1x,i0))') 'soft_pair', iqexpnb(i), jqexpnb(i)
    end do
    call wint('nel_scale', nel_scale)
    do i = 1, nel_scale
      write(out, '(a,2(1x,i0),10(1x,a))') 'el_scale', qq_el_scale(i)%iqat, qq_el_scale(i)%jqat, &
        (h8(qq_el_scale(i)%el_scale(s)), s = 1, nstates)
    end do
    call wint('nexspec', nexspec)
    do i = 1, nexspec
      write(out, '(a,2(1x,i0),1x,10a1)') 'excluded_pair', exspec(i)%i, exspec(i)%j, &
        (lg(exspec(i)%flag(s)), s = 1, nstates)
    end do
    nl = 0
    if (allocated(qbondlib)) nl = size(qbondlib)
    call wint('nqbondlib', nl)
    do i = 1, nl
      write(out, '(a,4(1x,a))') 'qbondlib', h8(qbondlib(i)%Dmz), h8(qbondlib(i)%amz), &
        h8(qbondlib(i)%r0), h8(qbondlib(i)%fk)
    end do
    call wint('nqbond', nqbond)
    do i = 1, nqbond
      write(out, '(a,2(1x,i0),10(1x,i0))') 'qbnd', qbnd(i)%i, qbnd(i)%j, (qbnd(i)%cod(s), s = 1, nstates)
    end do
    nl = 0
    if (allocated(qanglib)) nl = size(qanglib)
    call wint('nqanglib', nl)
    do i = 1, nl
      write(out, '(a,4(1x,a))') 'qanglib', h8(qanglib(i)%fk), h8(qanglib(i)%ang0), &
        h8(qanglib(i)%ureyfk), h8(qanglib(i)%ureyr0)
    end do
    call wint('nqangle', nqangle)
    do i = 1, nqangle
      write(out, '(a,3(1x,i0),10(1x,i0))') 'qang', qang(i)%i, qang(i)%j, qang(i)%k, &
        (qang(i)%cod(s), s = 1, nstates)
    end do
    nl = 0
    if (allocated(qfktor)) nl = size(qfktor)
    call wint('nqtorlib', nl)
    do i = 1, nl
      write(out, '(a,3(1x,a))') 'qtorlib', h8(qfktor(i)), h8(qrmult(i)), h8(qdeltor(i))
    end do
    call wint('nqtor', nqtor)
    do i = 1, nqtor
      write(out, '(a,4(1x,i0),10(1x,i0))') 'qtor', iqtor(i), jqtor(i), kqtor(i), lqtor(i), &
        (qtorcod(i, s), s = 1, nstates)
    end do
    nl = 0
    if (allocated(qfkimp)) nl = size(qfkimp)
    call wint('nqimplib', nl)
    do i = 1, nl
      write(out, '(a,2(1x,a))') 'qimplib', h8(qfkimp(i)), h8(qimp0(i))
    end do
    call wint('nqimp', nqimp)
    do i = 1, nqimp
      write(out, '(a,4(1x,i0),10(1x,i0))') 'qimp', iqimp(i), jqimp(i), kqimp(i), lqimp(i), &
        (qimpcod(i, s), s = 1, nstates)
    end do
    call wint('nang_coupl', nang_coupl)
    do i = 1, nang_coupl
      write(out, '(a,2(1x,i0))') 'ang_coupl', iang_coupl(1, i), iang_coupl(2, i)
    end do
    call wint('ntor_coupl', ntor_coupl)
    do i = 1, ntor_coupl
      write(out, '(a,2(1x,i0))') 'tor_coupl', itor_coupl(1, i), itor_coupl(2, i)
    end do
    call wint('nimp_coupl', nimp_coupl)
    do i = 1, nimp_coupl
      write(out, '(a,3(1x,i0))') 'imp_coupl', iimp_coupl(1, i), iimp_coupl(2, i), iimp_coupl(3, i)
    end do
    call wint('nqshake', nqshake)
    do i = 1, nqshake
      write(out, '(a,2(1x,i0),10(1x,a))') 'qshake', iqshake(i), jqshake(i), &
        (h8(qshake_dist(i, s)), s = 1, nstates)
    end do
    call wint('noffd', noffd)
    do i = 1, noffd
      write(out, '(a,4(1x,i0),2(1x,a))') 'offd', offd(i)%i, offd(i)%j, offd2(i)%k, offd2(i)%l, &
        h8(offd2(i)%A), h8(offd2(i)%mu)
    end do
    if (has_softcore) then
      do i = 1, nqat
        write(out, '(a,10(1x,a))') 'alpha_max', (h8(alpha_max(i, s)), s = 1, nstates)
      end do
    end if
    do i = 1, nqat
      do j = 1, natyps + nqat
        write(out, '(a,10(1x,a))') 'sc_lookup', (h8(sc_lookup(i, j, s)), s = 1, nstates)
      end do
    end do
  end subroutine fep_mode
end program reader_dump
