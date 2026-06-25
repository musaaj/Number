use super::Numpy;
use std::fmt;

impl<T: fmt::Display> fmt::Display for Numpy<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (rows, cols) = self.shape;

        writeln!(f, "Np Array {}x{}: ", rows, cols)?;

        for i in 0..rows {
            write!(f, "[ ")?;
            for j in 0..cols {
                // Use the branchless stride formula to locate the element!
                let flat_idx = (i * self.strides.0) + (j * self.strides.1);
                let val = &self.data[flat_idx];

                write!(f, "{} ", val)?;
            }
            writeln!(f, "]")?;
        }

        Ok(())
    }
}
