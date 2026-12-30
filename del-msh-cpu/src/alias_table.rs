use rand::{Rng, RngExt};
use std::collections::VecDeque;

/// 離散分布を O(1) でサンプリングする Alias Table
pub struct AliasTable {
    pub prob: Vec<f32>,  // 各スロットのメイン確率 (0..=1)
    pub alias: Vec<u32>, // メインが外れたときの代替インデックス
    pub sum_w: f64,      // 元の重みの総和（pdf計算に使う）
}

impl AliasTable {
    /// 重み配列から AliasTable を構築する
    /// weights[i] >= 0 を想定
    pub fn new(weights: &[f32]) -> Self {
        let n = weights.len();
        assert!(n > 0);

        // 総和
        let sum_w: f64 = weights.iter().map(|&w| w.max(0.0) as f64).sum();

        // 全てゼロの場合は一様分布にする
        if sum_w == 0.0 {
            let prob = vec![1.0f32; n];
            let alias = (0..n as u32).collect();
            return AliasTable {
                prob,
                alias,
                sum_w: n as f64,
            };
        }

        // 正規化された確率を N 倍したもの
        // p[i] = weights[i] / sum_w * N
        let n_f = n as f64;
        let mut p: Vec<f64> = weights
            .iter()
            .map(|&w| (w.max(0.0) as f64) * n_f / sum_w)
            .collect();

        let mut small = VecDeque::new();
        let mut large = VecDeque::new();

        for (i, &pi) in p.iter().enumerate() {
            if pi < 1.0 {
                small.push_back(i);
            } else {
                large.push_back(i);
            }
        }

        let mut prob = vec![0.0f32; n];
        let mut alias = vec![0u32; n];

        // Vose のアルゴリズム
        // 片方だけが空のときに要素を失わないように、両方あることを確認してから取り出す
        while let (Some(&s), Some(&l)) = (small.front(), large.front()) {
            small.pop_front();
            large.pop_front();
            prob[s] = p[s] as f32;
            alias[s] = l as u32;

            p[l] = (p[l] + p[s]) - 1.0; // p[l] -= (1 - p[s])

            if p[l] < 1.0 {
                small.push_back(l);
            } else {
                large.push_back(l);
            }
        }

        // 残りは全て 1 に丸める
        for i in large.into_iter().chain(small) {
            prob[i] = 1.0;
            alias[i] = i as u32;
        }

        AliasTable { prob, alias, sum_w }
    }

    /// 1 サンプル取得（添字を返す）
    pub fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> usize {
        let n = self.prob.len();
        debug_assert!(n > 0);

        let i = rng.random_range(0..n);
        let r: f32 = rng.random(); // [0,1)
        if r < self.prob[i] {
            i
        } else {
            self.alias[i] as usize
        }
    }
}

/// the probability of each element computed from the table must be proportional to its weight
#[test]
fn test_probability() {
    use rand::SeedableRng;
    let mut rng = rand_chacha::ChaChaRng::seed_from_u64(0);
    let mut weights_list = vec![
        vec![3.0],
        vec![1.0; 4],
        vec![0.0; 3], // uniform distribution if all the weights are zero
        vec![0.0, 0.0, 5.0, 0.0],
        (0..16).map(|i| 1.0 + i as f32).collect(),
    ];
    for n in [2, 7, 100, 1000] {
        weights_list.push((0..n).map(|_| rng.random::<f32>().powi(4)).collect());
    }
    for weights in weights_list {
        let table = AliasTable::new(&weights);
        let n = weights.len();
        let mut elem2prob = vec![0f64; n];
        for i in 0..n {
            let prob = table.prob[i] as f64;
            elem2prob[i] += prob / n as f64;
            elem2prob[table.alias[i] as usize] += (1.0 - prob) / n as f64;
        }
        let is_all_zero = weights.iter().all(|&w| w == 0.0);
        for i in 0..n {
            let w = if is_all_zero { 1.0 } else { weights[i] as f64 };
            let diff = (elem2prob[i] - w / table.sum_w).abs();
            assert!(diff < 1.0e-6, "n: {n}, i: {i}, diff: {diff}");
        }
    }
}
