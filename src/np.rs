mod display;
mod eye;
mod ops;

/// A lightweight 2D array (matrix) implementation that supports efficient
/// operations like O(1) transposition using striding.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Numpy<T> {
    pub(crate) shape: (usize, usize),
    pub(crate) strides: (usize, usize),
    pub data: Vec<T>,
}

impl<T> Numpy<T> {
    /// Creates a new `Numpy` matrix with the given dimensions and data.
    ///
    /// # Errors
    ///
    /// Returns an error if the length of the `data` vector does not match `rows * cols`.
    ///
    /// # Examples
    ///
    /// ```
    /// use number::np::Numpy;
    /// let a = Numpy::new(2, 2, vec![1, 2, 3, 4]).unwrap();
    /// assert_eq!(a.shape, (2, 2));
    /// ```
    pub fn new(rows: usize, cols: usize, data: Vec<T>) -> Result<Self, String> {
        if data.len() != rows * cols {
            return Err(format!("invalid shape"));
        }
        Ok(Self {
            shape: (rows, cols),
            strides: (cols, 1),
            data: data,
        })
    }

    /// Transposes the matrix in-place.
    ///
    /// This is an O(1) operation as it only swaps the shape and strides
    /// without modifying the underlying data.
    ///
    /// # Examples
    ///
    /// ```
    /// use number::np::Numpy;
    /// let mut a = Numpy::new(2, 3, vec![1, 2, 3, 4, 5, 6]).unwrap();
    /// a.transpose();
    /// assert_eq!(a.shape, (3, 2));
    /// ```
    pub fn transpose(&mut self) {
        self.shape = (self.shape.1, self.shape.0);
        self.strides = (self.strides.1, self.strides.0);
    }

    pub fn get(&self, row: usize, col: usize) -> Result<T, String>
    where
        T: Clone + Copy,
    {
        if row >= self.shape.0 || col >= self.shape.1 {
            return Err("Index out of bound".into());
        }
        let idx = row * self.strides.0 + col * self.strides.1;
        unsafe { Ok(*self.data.get_unchecked(idx)) }
    }
}

impl<T> Numpy<T>
where
    T: Default + Clone,
{
    /// Creates a new matrix of the given dimensions filled with the default value of `T`.
    ///
    /// # Examples
    ///
    /// ```
    /// use number::np::Numpy;
    /// let a = Numpy::<i32>::zeros(2, 2).unwrap();
    /// assert_eq!(a.data, vec![0, 0, 0, 0]);
    /// ```
    pub fn zeros(rows: usize, cols: usize) -> Result<Self, String> {
        let data = vec![T::default(); rows * cols];
        Self::new(rows, cols, data)
    }
}

impl<T> Numpy<T>
where
    T: Copy + Clone,
{
    /// Returns the element at the logical index `idx`.
    ///
    /// The logical index is calculated as if the matrix were a flattened
    /// row-major array, regardless of whether the matrix has been transposed.
    ///
    /// # Errors
    ///
    /// Returns an error if `idx` is out of the matrix bounds.
    ///
    /// # Examples
    ///
    /// ```
    /// use number::np::Numpy;
    /// let mut a = Numpy::new(2, 3, vec![1, 2, 3, 4, 5, 6]).unwrap();
    /// assert_eq!(a.ith(1).unwrap(), 2);
    /// a.transpose();
    /// assert_eq!(a.ith(1).unwrap(), 4); // Logical [0,1] is now original [1,0]
    /// ```
    pub fn ith(&self, idx: usize) -> Result<T, String> {
        if idx >= self.shape.0 * self.shape.1 {
            return Err("Index out of range".into());
        }
        let row = idx / self.shape.1;
        let col = idx % self.shape.1;
        let index = self.strides.0 * row + self.strides.1 * col;
        Ok(self.data[index])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ith_normal() {
        let a = Numpy::new(2, 3, vec![1, 2, 3, 4, 5, 6]).unwrap();
        assert_eq!(a.ith(0).unwrap(), 1);
        assert_eq!(a.ith(1).unwrap(), 2);
        assert_eq!(a.ith(2).unwrap(), 3);
        assert_eq!(a.ith(3).unwrap(), 4);
        assert_eq!(a.ith(4).unwrap(), 5);
        assert_eq!(a.ith(5).unwrap(), 6);
    }

    #[test]
    fn test_ith_transposed() {
        let mut a = Numpy::new(2, 3, vec![1, 2, 3, 4, 5, 6]).unwrap();
        a.transpose();
        // Logical view: [[1, 4], [2, 5], [3, 6]]
        assert_eq!(a.ith(0).unwrap(), 1);
        assert_eq!(a.ith(1).unwrap(), 4); // The specific case you mentioned
        assert_eq!(a.ith(2).unwrap(), 2);
        assert_eq!(a.ith(3).unwrap(), 5);
        assert_eq!(a.ith(4).unwrap(), 3);
        assert_eq!(a.ith(5).unwrap(), 6);
    }

    #[test]
    fn test_ith_out_of_bounds() {
        let a = Numpy::new(2, 2, vec![1, 2, 3, 4]).unwrap();
        assert!(a.ith(4).is_err());
        assert!(a.ith(100).is_err());
    }

    #[test]
    fn test_ith_zeros() {
        let a = Numpy::<i32>::zeros(2, 2).unwrap();
        assert_eq!(a.ith(0).unwrap(), 0);
        assert_eq!(a.ith(3).unwrap(), 0);
    }

    #[test]
    fn test_get_normal() {
        let a = Numpy::new(2, 3, vec![1, 2, 3, 4, 5, 6]).unwrap();
        assert_eq!(a.get(0, 0).unwrap(), 1);
        assert_eq!(a.get(0, 1).unwrap(), 2);
        assert_eq!(a.get(0, 2).unwrap(), 3);
        assert_eq!(a.get(1, 0).unwrap(), 4);
        assert_eq!(a.get(1, 1).unwrap(), 5);
        assert_eq!(a.get(1, 2).unwrap(), 6);
    }

    #[test]
    fn test_get_transposed() {
        let mut a = Numpy::new(2, 3, vec![1, 2, 3, 4, 5, 6]).unwrap();
        a.transpose(); // Shape (3, 2)
        // Logical: [[1, 4], [2, 5], [3, 6]]
        assert_eq!(a.get(0, 0).unwrap(), 1);
        assert_eq!(a.get(0, 1).unwrap(), 4);
        assert_eq!(a.get(1, 0).unwrap(), 2);
        assert_eq!(a.get(1, 1).unwrap(), 5);
        assert_eq!(a.get(2, 0).unwrap(), 3);
        assert_eq!(a.get(2, 1).unwrap(), 6);
    }

    #[test]
    fn test_get_out_of_bounds() {
        let a = Numpy::new(2, 2, vec![1, 2, 3, 4]).unwrap();
        assert!(a.get(2, 0).is_err());
        assert!(a.get(0, 2).is_err());
        assert!(a.get(5, 5).is_err());
    }
}

impl<T> Numpy<T>
where
    T: Copy + Clone,
{
    fn broadcast_op<F>(&self, rhs: &Numpy<T>, f: F) -> Result<Self, String>
    where
        F: Fn(T, T) -> T,
    {
        let rows_compat = self.shape.0 == rhs.shape.0 || self.shape.0 == 1 || rhs.shape.0 == 1;
        let cols_compat = self.shape.1 == rhs.shape.1 || self.shape.1 == 1 || rhs.shape.1 == 1;
        if !rows_compat || !cols_compat {
            return Err("Shapes are not broadcastable".into());
        }
        let row = if self.shape.0 > rhs.shape.0 {
            self.shape.0
        } else {
            rhs.shape.0
        };

        let col = if self.shape.1 > rhs.shape.0 {
            self.shape.1
        } else {
            rhs.shape.1
        };

        let size = row * col;

        let self_row_stride = if self.shape.0 > 1 { self.strides.0 } else { 0 };
        let self_col_stride = if self.shape.1 > 1 { self.strides.1 } else { 0 };
        let rhs_row_stride = if rhs.shape.0 > 1 { rhs.strides.0 } else { 0 };
        let rhs_col_stride = if rhs.shape.1 > 1 { rhs.strides.1 } else { 0 };

        let mut data = Vec::<T>::with_capacity(size);

        let mut self_row_start = 0;
        let mut rhs_row_start = 0;
        for _ in 0..row {
            let mut self_col_start = self_row_start;
            let mut rhs_col_start = rhs_row_start;
            for _ in 0..col {
                unsafe {
                    data.push(f(
                        *self.data.get_unchecked(self_col_start),
                        *rhs.data.get_unchecked(rhs_col_start),
                    ));
                }
                self_col_start += self_col_stride;
                rhs_col_start += rhs_col_stride;
            }
            self_row_start += self_row_stride;
            rhs_row_start += rhs_row_stride;
        }

        Self::new(row, col, data)
    }
}
