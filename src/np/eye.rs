use crate::np::Numpy;

macro_rules! impl_eye_for_primitives {
    ($($t:ty),*) => {
        $(
            impl Numpy<$t> {
                /// Creates an identity matrix of size `dim` x `dim`.
                ///
                /// An identity matrix has ones on the main diagonal and zeros elsewhere.
                ///
                /// # Examples
                ///
                /// ```
                /// use number::np::Numpy;
                /// let a = Numpy::<i32>::eye(2);
                /// assert_eq!(a.data, vec![1, 0, 0, 1]);
                /// ```
                pub fn eye(dim: usize) -> Self {
                    let mut mat = Self::zeros(dim, dim).unwrap();
                    let size = dim * dim;
                    let mut i = 0;
                    while i < size {
                        mat.data[i] = 1 as $t;
                        i += dim + 1
                    }
                    mat
                }
            }
        )*
    };
}

impl_eye_for_primitives!(i8, i16, i32, i64, u8, u16, u32, u64, f32, f64);

#[cfg(test)]
mod tests {
    use super::Numpy;

    #[test]
    fn test_eye_0() {
        let a = Numpy::<i32>::eye(0);
        assert_eq!(a.data, vec![]);
        assert_eq!(a.shape, (0, 0));
    }

    #[test]
    fn test_eye_1() {
        let a = Numpy::<i32>::eye(1);
        assert_eq!(a.data, vec![1]);
        assert_eq!(a.shape, (1, 1));
    }

    #[test]
    fn test_eye_2() {
        let a = Numpy::<i32>::eye(2);
        assert_eq!(a.data, vec![1, 0, 0, 1]);
        assert_eq!(a.shape, (2, 2));
    }

    #[test]
    fn test_eye_3() {
        let a = Numpy::<i32>::eye(3);
        assert_eq!(a.data, vec![1, 0, 0, 0, 1, 0, 0, 0, 1]);
        assert_eq!(a.shape, (3, 3));
    }

    #[test]
    fn test_eye_f32() {
        let a = Numpy::<f32>::eye(2);
        assert_eq!(a.data, vec![1.0, 0.0, 0.0, 1.0]);
        assert_eq!(a.shape, (2, 2));
    }
}
