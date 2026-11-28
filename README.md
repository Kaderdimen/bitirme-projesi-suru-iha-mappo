# Derin Pekiştirmeli Öğrenme ile Sürü İHA'larda Otonom Alan Tarama ve Çarpışma Önleme

**Kurum:** Van Yüzüncü Yıl Üniversitesi — Mühendislik Fakültesi, Bilgisayar Mühendisliği Bölümü  
**Kapsam:** Lisans Bitirme Projesi  
**Geliştirici:** Kader Dimen

## Dizin Yapısı
* `agents/` — PPO ve MAPPO (CTDE) eğitim/test betikleri
* `baselines/` — Yapay Potansiyel Alan (APF) karşılaştırma ve haberleşme kaybı deneyleri
* `envs/` — Tek İHA (Gymnasium) ve 3 İHA sürü (PettingZoo ParallelEnv) ortamları
* `models/` — Eğitilmiş PyTorch dağıtık aktör ağırlıkları (`swarm_mappo_actor.pt`)
* `figures/` — Eğitim eğrileri, yörünge analizleri ve karşılaştırma grafikleri
* `ros2_ws/` — ROS 2 (Lyrical) ve Gazebo (Harmonic) 3B doğrulama paketi (`swarm_uav_bringup`)
* `docs/` — Bitirme projesi raporu ve sunum dokümanları
