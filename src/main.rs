mod linalg;
mod np;

use crate::linalg::dot;
use crate::np::Numpy;

struct SimpleRng {
    state: u64,
}

impl SimpleRng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_f64(&mut self) -> f64 {
        self.state = self.state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.state as f64) / (u64::MAX as f64)
    }

    fn next_range(&mut self, min: f64, max: f64) -> f64 {
        min + (max - min) * self.next_f64()
    }
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn sigmoid_derivative(x: f64) -> f64 {
    let s = sigmoid(x);
    s * (1.0 - s)
}

fn map_numpy<T, U, F>(np: &Numpy<T>, f: F) -> Numpy<U>
where
    T: Copy,
    U: Copy + Default,
    F: Fn(T) -> U,
{
    let rows = np.shape.0;
    let cols = np.shape.1;
    let mut data = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            data.push(f(np.get(r, c).unwrap()));
        }
    }
    Numpy::new(rows, cols, data).unwrap()
}

struct Layer {
    weights: Numpy<f64>,
    biases: Numpy<f64>,
    z: Option<Numpy<f64>>,
    a: Option<Numpy<f64>>,
}

impl Layer {
    fn new(input_dim: usize, output_dim: usize, rng: &mut SimpleRng) -> Self {
        let mut w_data = Vec::with_capacity(input_dim * output_dim);
        for _ in 0..input_dim * output_dim {
            w_data.push(rng.next_range(-1.0, 1.0));
        }
        let mut b_data = Vec::with_capacity(output_dim);
        for _ in 0..output_dim {
            b_data.push(rng.next_range(-1.0, 1.0));
        }
        Self {
            weights: Numpy::new(input_dim, output_dim, w_data).unwrap(),
            biases: Numpy::new(1, output_dim, b_data).unwrap(),
            z: None,
            a: None,
        }
    }

    fn forward(&mut self, input: &Numpy<f64>) -> Numpy<f64> {
        let z = dot(input, &self.weights).unwrap() + self.biases.clone();
        let z = z.unwrap();
        let a = map_numpy(&z, sigmoid);
        self.z = Some(z.clone());
        self.a = Some(a.clone());
        a
    }
}

struct NeuralNetwork {
    layers: Vec<Layer>,
    lr: f64,
}

impl NeuralNetwork {
    fn new(dims: &[usize], lr: f64, seed: u64) -> Self {
        let mut rng = SimpleRng::new(seed);
        let mut layers = Vec::new();
        for i in 0..dims.len() - 1 {
            layers.push(Layer::new(dims[i], dims[i + 1], &mut rng));
        }
        Self { layers, lr }
    }

    fn forward(&mut self, input: &Numpy<f64>) -> Numpy<f64> {
        let mut current_input = input.clone();
        for layer in &mut self.layers {
            current_input = layer.forward(&current_input);
        }
        current_input
    }

    fn backward(&mut self, input: &Numpy<f64>, target: &Numpy<f64>) {
        let layers_count = self.layers.len();
        let mut as_vals = vec![input.clone()];
        let mut zs_vals = vec![];
        
        for layer in &self.layers {
            as_vals.push(layer.a.as_ref().unwrap().clone());
            zs_vals.push(layer.z.as_ref().unwrap().clone());
        }

        let mut delta = {
            let output = as_vals.last().unwrap();
            let diff = output - target;
            let diff = diff.unwrap();
            let z_last = zs_vals.last().unwrap();
            let deriv = map_numpy(z_last, sigmoid_derivative);
            (&diff * &deriv).unwrap()
        };

        for i in (0..layers_count).rev() {
            let a_prev = as_vals[i].clone();
            let mut a_prev_t = a_prev.clone();
            a_prev_t.transpose();

            let d_weights = dot(&a_prev_t, &delta).unwrap();
            let d_biases = delta.clone();

            let w_current = self.layers[i].weights.clone();
            let mut w_t = w_current.clone();
            w_t.transpose();
            
            let next_delta = dot(&delta, &w_t).unwrap();
            
            if i > 0 {
                let z_prev = &zs_vals[i-1];
                let deriv_prev = map_numpy(z_prev, sigmoid_derivative);
                delta = (&next_delta * &deriv_prev).unwrap();
            }

            // Update weights and biases
            let lr_mat = Numpy::new(1, 1, vec![self.lr]).unwrap();
            
            let w_grad = &d_weights * &lr_mat;
            let w_grad = w_grad.unwrap();
            self.layers[i].weights = (&self.layers[i].weights - &w_grad).unwrap();
            
            let b_grad = &d_biases * &lr_mat;
            let b_grad = b_grad.unwrap();
            self.layers[i].biases = (&self.layers[i].biases - &b_grad).unwrap();
        }
    }

    fn train(&mut self, inputs: &[Numpy<f64>], targets: &[Numpy<f64>], epochs: usize) {
        for epoch in 0..epochs {
            let mut total_error = 0.0;
            for (input, target) in inputs.iter().zip(targets.iter()) {
                let output = self.forward(input);
                let diff = &output - target;
                let diff = diff.unwrap();
                
                // Simple MSE error
                for i in 0..diff.data.len() {
                    total_error += diff.data[i] * diff.data[i];
                }
                
                self.backward(input, target);
            }
            if epoch % 1000 == 0 {
                println!("Epoch {}: Error {}", epoch, total_error / inputs.len() as f64);
            }
        }
    }
}

fn main() {
    // XOR Data
    let inputs = vec![
        Numpy::new(1, 2, vec![0.0, 0.0]).unwrap(),
        Numpy::new(1, 2, vec![0.0, 1.0]).unwrap(),
        Numpy::new(1, 2, vec![1.0, 0.0]).unwrap(),
        Numpy::new(1, 2, vec![1.0, 1.0]).unwrap(),
    ];
    let targets = vec![
        Numpy::new(1, 1, vec![0.0]).unwrap(),
        Numpy::new(1, 1, vec![1.0]).unwrap(),
        Numpy::new(1, 1, vec![1.0]).unwrap(),
        Numpy::new(1, 1, vec![0.0]).unwrap(),
    ];

    let mut nn = NeuralNetwork::new(&[2, 3, 1], 0.5, 42);
    
    println!("Training XOR...");
    nn.train(&inputs, &targets, 10000);

    println!("\nResults:");
    for input in &inputs {
        let output = nn.forward(input);
        println!("Input: {:?}, Output: {:?}", input.data, output.data);
    }
}
