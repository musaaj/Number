mod linalg;
mod np;
use crate::np::Numpy;
use crate::linalg::{dot};

fn main() {
    let mut A: Numpy<i32> = Numpy::new(1, 3, vec![1, 2, 3]).unwrap();
    let mut B: Numpy<i32> = Numpy::new(3, 1, vec![4, 5, 6]).unwrap();
    let C = dot(&A, &B).unwrap();
    println!("{}", C);

    let a = Numpy::new(2, 3, vec![1, 2, 3, 4, 5, 6]).unwrap();
    // B (3x2) = [7, 8]
    //           [9, 10]
    //           [11, 12]
    let b = Numpy::new(3, 2, vec![7, 8, 9, 10, 11, 12]).unwrap();

    // Result (2x2):
    // [1*7+2*9+3*11, 1*8+2*10+3*12] = [58, 64]
    // [4*7+5*9+6*11, 4*8+5*10+6*12] = [138, 154]
    let res = dot(&a, &b).unwrap();
    println!("{res}")
}
