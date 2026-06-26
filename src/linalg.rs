use crate::np::Numpy;
use std::fmt::{Debug, Display};
use std::ops::{AddAssign, Mul};

pub fn norm<T: Default + Copy + AddAssign + Mul<Output = T> + Into<f64>>(vector: &Numpy<T>) -> f64 {
    let len = vector.shape.0 * vector.shape.1;
    let mut result: f64 = 0.0;
    for i in 0..len {
        unsafe {
            let item = *vector.data.get_unchecked(i);
            let item_f64: f64 = item.into();
            result += item_f64 * item_f64;
        }
    }
    result.sqrt()
}

pub fn dot<T: Default + Copy + AddAssign + Mul<Output = T>>(
    lhs: &Numpy<T>,
    rhs: &Numpy<T>,
) -> Result<Numpy<T>, String> {
    if lhs.shape.1 != rhs.shape.0 {
        return Err("Shape mismatch".into());
    }

    let lhs_rows = lhs.shape.0;
    let lhs_cols = lhs.shape.1;
    let rhs_rows = rhs.shape.0;
    let rhs_cols = rhs.shape.1;
    let lhs_row_strides = if lhs.shape.0 > 1 { lhs.strides.0 } else { 0 };
    let lhs_col_strides = if lhs.shape.1 > 1 { lhs.strides.1 } else { 0 };
    let rhs_row_strides = if rhs.shape.0 > 1 { rhs.strides.0 } else { 0 };
    let rhs_col_strides = if rhs.shape.1 > 1 { rhs.strides.1 } else { 0 };

    let mut lhs_row_start = 0;
    let mut data = Vec::<T>::with_capacity(rhs_rows * lhs_cols);
    for _ in 0..lhs_rows {
        let mut rhs_col_start = 0;
        for _ in 0..rhs_cols {
            let mut rhs_row_start = 0;
            let mut lhs_col_start = 0;
            let mut item = T::default();
            for _ in 0..rhs_rows {
                unsafe {
                item += *rhs.data.get_unchecked(rhs_row_start + rhs_col_start)
                    * *lhs.data.get_unchecked(lhs_row_start + lhs_col_start);
                }
                rhs_row_start += rhs_row_strides;
                lhs_col_start += lhs_col_strides;
            }
            data.push(item);
            rhs_col_start += rhs_col_strides;
        }
        lhs_row_start += lhs_row_strides;
    }
    Ok(Numpy::<T>::new(lhs_rows, rhs_cols, data)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::np::Numpy;

    #[test]
    fn test_norm_i32() {
        // We use a square matrix because the current implementation uses shape.1 * shape.1
        let a = Numpy::new(3, 3, vec![1, 0, 0, 0, 2, 0, 0, 0, 2]).unwrap();
        let res = norm(&a);
        assert_eq!(res, 3.0);
    }

    #[test]
    fn test_norm_f32() {
        let a = Numpy::new(2, 2, vec![3.0, 0.0, 0.0, 4.0]).unwrap();
        let res = norm(&a);
        assert_eq!(res, 5.0);
    }

    #[test]
    fn test_norm_f64() {
        let a = Numpy::new(1, 1, vec![10.0]).unwrap();
        let res = norm(&a);
        assert_eq!(res, 10.0);
    }

    #[test]
    fn test_norm_zero() {
        let a = Numpy::new(2, 2, vec![0.0, 0.0, 0.0, 0.0]).unwrap();
        let res = norm(&a);
        assert_eq!(res, 0.0);
    }

    #[test]
    fn test_dot_basic() {
        // A (2x3) = [1, 2, 3]
        //           [4, 5, 6]
        let a = Numpy::new(2, 3, vec![1, 2, 3, 4, 5, 6]).unwrap();
        // B (3x2) = [7, 8]
        //           [9, 10]
        //           [11, 12]
        let b = Numpy::new(3, 2, vec![7, 8, 9, 10, 11, 12]).unwrap();

        // Result (2x2):
        // [1*7+2*9+3*11, 1*8+2*10+3*12] = [58, 64]
        // [4*7+5*9+6*11, 4*8+5*10+6*12] = [139, 154]
        let res = dot(&a, &b).unwrap();
        assert_eq!(res.data, vec![58, 64, 139, 154]);
        assert_eq!(res.shape, (2, 2));
    }

    #[test]
    fn test_dot_matrix_vector() {
        // A (2x3) = [1, 2, 3]
        //           [4, 5, 6]
        let a = Numpy::new(2, 3, vec![1, 2, 3, 4, 5, 6]).unwrap();
        // B (3x1) = [1]
        //           [2]
        //           [3]
        let b = Numpy::new(3, 1, vec![1, 2, 3]).unwrap();

        // Result (2x1):
        // [1*1 + 2*2 + 3*3] = [14]
        // [4*1 + 5*2 + 6*3] = [32]
        let res = dot(&a, &b).unwrap();
        assert_eq!(res.data, vec![14, 32]);
        assert_eq!(res.shape, (2, 1));
    }

    #[test]
    fn test_dot_shape_mismatch() {
        let a = Numpy::new(2, 3, vec![1, 2, 3, 4, 5, 6]).unwrap();
        let b = Numpy::new(2, 3, vec![1, 2, 3, 4, 5, 6]).unwrap();

        let res = dot(&a, &b);
        assert!(res.is_err());
    }

    #[test]
    fn test_dot_identity() {
        let a = Numpy::new(2, 2, vec![1, 2, 3, 4]).unwrap();
        let id = Numpy::new(2, 2, vec![1, 0, 0, 1]).unwrap();

        let res = dot(&a, &id).unwrap();
        assert_eq!(res.data, vec![1, 2, 3, 4]);
        assert_eq!(res.shape, (2, 2));
    }

    #[test]
    fn test_dot_row_by_col() {
        // Row Vector A (1x3) = [1, 2, 3]
        let a = Numpy::new(1, 3, vec![1, 2, 3]).unwrap();
        // Col Vector B (3x1) = [4]
        //                      [5]
        //                      [6]
        let b = Numpy::new(3, 1, vec![4, 5, 6]).unwrap();

        // Result (1x1): [1*4 + 2*5 + 3*6] = [4 + 10 + 18] = [32]
        let res = dot(&a, &b).unwrap();
        assert_eq!(res.data, vec![32]);
        assert_eq!(res.shape, (1, 1));
    }
}
