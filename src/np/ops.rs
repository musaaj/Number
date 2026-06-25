use super::Numpy;
use std::ops::{Add, Div, Mul, Sub};

/// Implements element-wise addition for `Numpy` matrices.
impl<'a, 'b, T> Add<&'b Numpy<T>> for &'a Numpy<T>
where
    T: Add<Output = T> + Clone + Copy,
{
    type Output = Result<Numpy<T>, String>;

    fn add(self, rhs: &'b Numpy<T>) -> Self::Output {
        //if self.shape != rhs.shape {
        //    return Err("Shapes must be the same for element-wise addition".to_string());
        //}

        self.broadcast_op(rhs, |a, b| a + b)
    }
}

/// Implements element-wise addition for owned `Numpy` matrices.
impl<T> Add for Numpy<T>
where
    T: Add<Output = T> + Clone + Copy,
{
    type Output = Result<Self, String>;

    fn add(self, rhs: Self) -> Self::Output {
        &self + &rhs
    }
}

/// Implements element-wise multiplication for `Numpy` matrices.
impl<'a, 'b, T> Mul<&'b Numpy<T>> for &'a Numpy<T>
where
    T: Mul<Output = T> + Clone + Copy,
{
    type Output = Result<Numpy<T>, String>;

    fn mul(self, rhs: &'b Numpy<T>) -> Self::Output {
        self.broadcast_op(rhs, |a, b| a * b)
    }
}

/// Implements element-wise multiplication for owned `Numpy` matrices.
impl<T> Mul for Numpy<T>
where
    T: Mul<Output = T> + Clone + Copy,
{
    type Output = Result<Self, String>;

    fn mul(self, rhs: Self) -> Self::Output {
        &self * &rhs
    }
}

/// Implements element-wise division for `Numpy` matrices.
impl<'a, 'b, T> Div<&'b Numpy<T>> for &'a Numpy<T>
where
    T: Div<Output = T> + Clone + Copy,
{
    type Output = Result<Numpy<T>, String>;

    fn div(self, rhs: &'b Numpy<T>) -> Self::Output {
        self.broadcast_op(rhs, |a, b| a / b)
    }
}

/// Implements element-wise division for owned `Numpy` matrices.
impl<T> Div for Numpy<T>
where
    T: Div<Output = T> + Clone + Copy,
{
    type Output = Result<Self, String>;

    fn div(self, rhs: Self) -> Self::Output {
        &self / &rhs
    }
}

/// Implements element-wise subtraction for `Numpy` matrices.
impl<'a, 'b, T> Sub<&'b Numpy<T>> for &'a Numpy<T>
where
    T: Sub<Output = T> + Clone + Copy,
{
    type Output = Result<Numpy<T>, String>;

    fn sub(self, rhs: &'b Numpy<T>) -> Self::Output {
        self.broadcast_op(rhs, |a, b| a - b)
    }
}

/// Implements element-wise subtraction for owned `Numpy` matrices.
impl<T> Sub for Numpy<T>
where
    T: Sub<Output = T> + Clone + Copy,
{
    type Output = Result<Self, String>;

    fn sub(self, rhs: Self) -> Self::Output {
        &self - &rhs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_add_contiguous() {
        let a = Numpy::new(2, 2, vec![1, 2, 3, 4]).unwrap();
        let b = Numpy::new(2, 2, vec![5, 6, 7, 8]).unwrap();
        let res = (&a + &b).unwrap();

        assert_eq!(res.data, vec![6, 8, 10, 12]);
        assert_eq!(res.shape, (2, 2));
    }

    #[test]
    fn test_add_mismatched_shapes() {
        let a = Numpy::new(2, 2, vec![1, 2, 3, 4]).unwrap();
        let b = Numpy::new(2, 3, vec![1, 2, 3, 4, 5, 6]).unwrap();
        let res = &a + &b;
        assert!(res.is_err());
    }

    #[test]
    fn test_add_owned() {
        let a = Numpy::new(2, 2, vec![1, 1, 1, 1]).unwrap();
        let b = Numpy::new(2, 2, vec![2, 2, 2, 2]).unwrap();
        let res = (a + b).unwrap();
        assert_eq!(res.data, vec![3, 3, 3, 3]);
    }

    #[test]
    fn test_add_transposed_mismatch() {
        let mut a = Numpy::new(2, 3, vec![1, 2, 3, 4, 5, 6]).unwrap();
        a.transpose(); // Shape (3, 2)

        let b = Numpy::new(3, 2, vec![1, 1, 1, 1, 1, 1]).unwrap(); // Shape (3, 2)

        let res = (&a + &b).unwrap();

        assert_eq!(res.data, vec![2, 5, 3, 6, 4, 7]);
    }

    #[test]
    fn test_mul_contiguous() {
        let a = Numpy::new(2, 2, vec![1, 2, 3, 4]).unwrap();
        let b = Numpy::new(2, 2, vec![5, 6, 7, 8]).unwrap();
        let res = (&a * &b).unwrap();

        assert_eq!(res.data, vec![5, 12, 21, 32]);
        assert_eq!(res.shape, (2, 2));
    }

    #[test]
    fn test_mul_mismatched_shapes() {
        let a = Numpy::new(2, 2, vec![1, 2, 3, 4]).unwrap();
        let b = Numpy::new(2, 3, vec![1, 2, 3, 4, 5, 6]).unwrap();
        let res = &a * &b;
        assert!(res.is_err());
    }

    #[test]
    fn test_mul_owned() {
        let a = Numpy::new(2, 2, vec![1, 2, 1, 2]).unwrap();
        let b = Numpy::new(2, 2, vec![3, 4, 3, 4]).unwrap();
        let res = (a * b).unwrap();
        assert_eq!(res.data, vec![3, 8, 3, 8]);
    }

    #[test]
    fn test_mul_transposed_mismatch() {
        let mut a = Numpy::new(2, 3, vec![1, 2, 3, 4, 5, 6]).unwrap();
        a.transpose(); // Shape (3, 2)

        let b = Numpy::new(3, 2, vec![1, 2, 1, 2, 1, 2]).unwrap(); // Shape (3, 2)

        let res = (&a * &b).unwrap();

        assert_eq!(res.data, vec![1, 8, 2, 10, 3, 12]);
    }

    #[test]
    fn test_div_contiguous() {
        let a = Numpy::new(2, 2, vec![10, 20, 30, 40]).unwrap();
        let b = Numpy::new(2, 2, vec![2, 4, 5, 8]).unwrap();
        let res = (&a / &b).unwrap();

        assert_eq!(res.data, vec![5, 5, 6, 5]);
        assert_eq!(res.shape, (2, 2));
    }

    #[test]
    fn test_div_mismatched_shapes() {
        let a = Numpy::new(2, 2, vec![1, 2, 3, 4]).unwrap();
        let b = Numpy::new(2, 3, vec![1, 2, 3, 4, 5, 6]).unwrap();
        let res = &a / &b;
        assert!(res.is_err());
    }

    #[test]
    fn test_div_owned() {
        let a = Numpy::new(2, 2, vec![10, 10, 10, 10]).unwrap();
        let b = Numpy::new(2, 2, vec![2, 2, 2, 2]).unwrap();
        let res = (a / b).unwrap();
        assert_eq!(res.data, vec![5, 5, 5, 5]);
    }

    #[test]
    fn test_div_transposed_mismatch() {
        let mut a = Numpy::new(2, 3, vec![10, 20, 30, 40, 50, 60]).unwrap();
        a.transpose(); // Shape (3, 2)

        let b = Numpy::new(3, 2, vec![2, 2, 2, 2, 2, 2]).unwrap(); // Shape (3, 2)

        let res = (&a / &b).unwrap();

        assert_eq!(res.data, vec![5, 20, 10, 25, 15, 30]);
    }

    #[test]
    fn test_sub_contiguous() {
        let a = Numpy::new(2, 2, vec![10, 20, 30, 40]).unwrap();
        let b = Numpy::new(2, 2, vec![1, 2, 3, 4]).unwrap();
        let res = (&a - &b).unwrap();

        assert_eq!(res.data, vec![9, 18, 27, 36]);
        assert_eq!(res.shape, (2, 2));
    }

    #[test]
    fn test_sub_mismatched_shapes() {
        let a = Numpy::new(2, 2, vec![1, 2, 3, 4]).unwrap();
        let b = Numpy::new(2, 3, vec![1, 2, 3, 4, 5, 6]).unwrap();
        let res = &a - &b;
        assert!(res.is_err());
    }

    #[test]
    fn test_sub_owned() {
        let a = Numpy::new(2, 2, vec![10, 10, 10, 10]).unwrap();
        let b = Numpy::new(2, 2, vec![2, 2, 2, 2]).unwrap();
        let res = (a - b).unwrap();
        assert_eq!(res.data, vec![8, 8, 8, 8]);
    }

    #[test]
    fn test_sub_transposed_mismatch() {
        let mut a = Numpy::new(2, 3, vec![10, 20, 30, 40, 50, 60]).unwrap();
        a.transpose(); // Shape (3, 2)

        let b = Numpy::new(3, 2, vec![1, 1, 1, 1, 1, 1]).unwrap(); // Shape (3, 2)

        let res = (&a - &b).unwrap();

        assert_eq!(res.data, vec![9, 39, 19, 49, 29, 59]);
    }

    #[test]
    fn test_add_column_broadcast() {
        // A = [2, 3, 4]
        //     [5, 6, 7]
        let a = Numpy::new(2, 3, vec![2, 3, 4, 5, 6, 7]).unwrap();

        // B = [1]
        //     [2]
        let b = Numpy::new(2, 1, vec![1, 2]).unwrap();

        // Expected: [2+1, 3+1, 4+1] = [3, 4, 5]
        //           [5+2, 6+2, 7+2] = [7, 8, 9]
        let res = (&a + &b).unwrap();

        assert_eq!(res.data, vec![3, 4, 5, 7, 8, 9]);
        assert_eq!(res.shape, (2, 3));
    }

    #[test]
    fn test_add_row_broadcast() {
        // A = [2, 3, 4]
        //     [5, 6, 7]
        let a = Numpy::new(2, 3, vec![2, 3, 4, 5, 6, 7]).unwrap();

        // B = [1, 2, 3]
        let b = Numpy::new(1, 3, vec![1, 2, 3]).unwrap();

        // Expected: [2+1, 3+2, 4+3] = [3, 5, 7]
        //           [5+1, 6+2, 7+3] = [6, 8, 10]
        let res = (&a + &b).unwrap();

        assert_eq!(res.data, vec![3, 5, 7, 6, 8, 10]);
        assert_eq!(res.shape, (2, 3));
    }

    #[test]
    fn test_add_scalar_broadcast() {
        let a = Numpy::new(2, 2, vec![1, 2, 3, 4]).unwrap();
        let b = Numpy::new(1, 1, vec![10]).unwrap();

        let res = (&a + &b).unwrap();

        assert_eq!(res.data, vec![11, 12, 13, 14]);
        assert_eq!(res.shape, (2, 2));
    }

    #[test]
    fn test_broadcast_mismatch() {
        let a = Numpy::new(2, 3, vec![1, 2, 3, 4, 5, 6]).unwrap();
        let b = Numpy::new(1, 2, vec![1, 2]).unwrap();

        let res = &a + &b;
        assert!(res.is_err());
    }
}
