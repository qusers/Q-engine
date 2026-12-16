! Grid oracle for rustFEP's port of the branch's qsoftcore module
! (docs/softcore-nonlinear.md). Compiled against qsoftcore.f90 of
! SOFTCORE_REVISION by softcore_cases.py; every input and output is printed
! as the hexadecimal bit pattern of the binary64 value.
program softcore_grid
  use qsoftcore
  implicit none
  real(8) :: c12s(4), c6s(4), qqs(3), rscs(5), r2s(7), sigmas(3), decs(5), alphas(2), qs(3)
  real(8) :: e, dv, r
  logical :: ov
  integer :: a, b, k
  c12s = [0.0_8, 2.5e6_8, 1.5e5_8, 0.0_8]
  c6s  = [0.0_8, 1.6e3_8, 0.0_8, 7.0e2_8]
  qqs  = [0.0_8, -39.5_8, 112.25_8]
  rscs = [0.0_8, 0.7_8, 2.9_8, 3.4_8, 5.1_8]
  r2s  = [0.0_8, 0.25_8, 2.0_8, 8.41_8, 11.56_8, 16.0_8, 49.0_8]
  sigmas = [0.0_8, 3.0_8, 3.4_8]
  decs = [-0.1_8, 0.0_8, 1.0e-4_8, 0.5_8, 1.0_8]
  alphas = [0.5_8, 0.85_8]
  qs = [0.0_8, -0.115_8, 0.834_8]
  do a = 1, 4
    do b = 1, 5
      do k = 1, 7
        call eval_gapsys_lj(c12s(a), c6s(a), rscs(b), r2s(k), e, dv, ov)
        call put('glj', [c12s(a), c6s(a), rscs(b), r2s(k)], [e, dv], ov)
        call eval_beutler_lj(c12s(a), c6s(a), rscs(b), r2s(k), e, dv, ov)
        call put('blj', [c12s(a), c6s(a), rscs(b), r2s(k)], [e, dv], ov)
        call put('gljd', [c12s(a), c6s(a), rscs(b), rscs(mod(b,5)+1), r2s(k)], &
                 [gapsys_lj_energy_difference(c12s(a), c6s(a), rscs(b), rscs(mod(b,5)+1), r2s(k))], .false.)
        call put('bljd', [c12s(a), c6s(a), rscs(b), rscs(mod(b,5)+1), r2s(k)], &
                 [beutler_lj_energy_difference(c12s(a), c6s(a), rscs(b), rscs(mod(b,5)+1), r2s(k))], .false.)
      end do
    end do
  end do
  do a = 1, 3
    do b = 1, 5
      do k = 1, 7
        call eval_gapsys_coulomb(qqs(a), rscs(b), r2s(k), e, dv, ov)
        call put('gq', [qqs(a), rscs(b), r2s(k)], [e, dv], ov)
        call eval_beutler_coulomb(qqs(a), rscs(b), r2s(k), e, dv, ov)
        call put('bq', [qqs(a), rscs(b), r2s(k)], [e, dv], ov)
        call put('gqd', [qqs(a), rscs(b), rscs(mod(b,5)+1), r2s(k)], &
                 [gapsys_coulomb_energy_difference(qqs(a), rscs(b), rscs(mod(b,5)+1), r2s(k))], .false.)
        call put('bqd', [qqs(a), rscs(b), rscs(mod(b,5)+1), r2s(k)], &
                 [beutler_coulomb_energy_difference(qqs(a), rscs(b), rscs(mod(b,5)+1), r2s(k))], .false.)
      end do
    end do
  end do
  do a = 1, 2
    do b = 1, 3
      do k = 1, 5
        r = gapsys_lj_radius(alphas(a), sigmas(b), decs(k))
        call put('glr', [alphas(a), sigmas(b), decs(k)], [r], .false.)
        r = beutler_lj_radius(alphas(a), sigmas(b), decs(k))
        call put('blr', [alphas(a), sigmas(b), decs(k)], [r], .false.)
        r = gapsys_coulomb_radius(3.0_8*alphas(a), 1.0_8, qs(b), qs(4-b), decs(k))
        call put('gqr', [3.0_8*alphas(a), 1.0_8, qs(b), qs(4-b), decs(k)], [r], .false.)
        r = beutler_coulomb_radius(100.0_8*alphas(a), decs(k))
        call put('bqr', [100.0_8*alphas(a), decs(k)], [r], .false.)
      end do
    end do
  end do
contains
  subroutine put(tag, inputs, outputs, ov)
    character(*), intent(in) :: tag
    real(8), intent(in) :: inputs(:), outputs(:)
    logical, intent(in) :: ov
    integer :: i
    write(*, '(a)', advance='no') tag
    do i = 1, size(inputs)
      write(*, '(1x,z16.16)', advance='no') transfer(inputs(i), 0_8)
    end do
    write(*, '(a)', advance='no') ' :'
    do i = 1, size(outputs)
      write(*, '(1x,z16.16)', advance='no') transfer(outputs(i), 0_8)
    end do
    write(*, '(1x,i1)') merge(1, 0, ov)
  end subroutine
end program
