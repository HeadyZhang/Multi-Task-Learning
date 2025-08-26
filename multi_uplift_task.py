import tensorflow as tf
import numpy as np
from utils.tf_utils import *

class T_Learner:
    def __init__(self,
                 x_dim,
                 sparse_x_len,
                 emb_size,
                 layer_units=None,
                 layer_activations=None,
                 n_towers=2,
                 tower_weights='0.5,0.5',
                 tower_units='64,32,2',
                 tower_activations='relu,relu,sigmoid',
                 fl_gamma=0.0,
                 fl_alpha=1.0,
                 alpha=0.5,
                 beta=0.2,
                 drm_coef=10,
                 base_coef=0.1,
                 lr=0.001,
                 logger=None,
                 bn_decay=0.9,
                 enable_drm=False,
                 use_sample_weight=False,
                 batch_norm=False,
                 iter_step=100,
                 g_propensity=False,
                 g_weight=None
                 ):

        self.logger = logger
        self.x_dim = x_dim
        self.sparse_x_len = sparse_x_len
        self.emb_size = emb_size
        self.lr = lr
        self.enable_drm = enable_drm
        self.batch_norm_decay = bn_decay
        self.batch_norm = batch_norm
        self.use_sample_weight = use_sample_weight
        self.g_propensity = g_propensity

        self.g_weight = g_weight

        self.layer_units = [int(x) for x in layer_units.split(',')] if type(layer_units) is not list \
            else layer_units

        self.layer_activations = list(map(lambda x: None if (x == 'None') else x, layer_activations.split(',')))  if type(layer_activations) is not list \
            else layer_activations

        self.tower_units = [int(x) for x in tower_units.split(',')] if type(tower_units) is not list \
            else tower_units
        self.tower_activations = list(map(lambda x: None if (x == 'None') else x, tower_activations.split(',')))  if type(tower_activations) is not list \
            else tower_activations
        if self.tower_units is not None and self.tower_activations is not None:
            assert len(self.tower_units) == len(
                self.tower_activations), 'layer units and activations length not match: %s vs %s' % (
            len(self.tower_units), len(self.tower_activations))

        self.tower_weights = [float(x) for x in tower_weights.split(',')]

        self.n_towers = n_towers


        self.fl_alpha = fl_alpha
        self.fl_gamma = fl_gamma

        self.alpha = alpha
        self.beta = beta

        self.base_coef = base_coef
        self.drm_coef = drm_coef

        self.x = None
        self.y = None
        self.w = None

        self.y_treatment = None
        self.y_pic = None
        self.y_hq = None
        self.t0_pic_pred = None
        self.t1_pic_pred = None
        self.t0_hq_pred = None
        self.t1_hq_pred = None
        self.q0 = None
        self.q1 = None
        self.g = 0

        self.loss = None
        self.loss_pic_drm = None
        self.loss_base = None

        self.global_step = None
        self.batch_norm_layer = None
        self.train_op = None
        self.ordr1_weights = None
        self.ordr2_emb_mat = None
        self.every_n_iter = iter_step


    def build_mlp_network(self, input_tensor, layer_units, layer_activations, is_train, disable_last_bn=False):
        input_x = input_tensor
        for i, (units, activation) in enumerate(zip(layer_units, layer_activations)):
            input_x = tf.keras.layers.Dense(units, activation=activation)(input_x)
            if self.batch_norm:
                if disable_last_bn and i == len(layer_units) - 1:
                    continue
                input_x = tf.keras.layers.BatchNormalization(trainable=is_train)(input_x)

        return input_x


    def base_model(self, x, is_training):

        with tf.compat.v1.variable_scope('var/fm_first_order', reuse=tf.compat.v1.AUTO_REUSE):
            self.ordr1_weights = tf.compat.v1.get_variable('weight_matrix',
                                                           shape=[self.x_dim, 1],
                                                           dtype=tf.float32,
                                                           initializer=tf.initializers.random_normal(stddev=0.01))
            first_ordr = tf.nn.embedding_lookup(self.ordr1_weights, x)  # [None, sparse_x_len, 1]

            first_ordr = tf.reduce_sum(first_ordr, 2)  # [None, sparse_x_len], deepFM中用于拼接的一阶向量

            intersect = tf.compat.v1.get_variable('intersect', shape=[1], dtype=tf.float32,
                                                  initializer=tf.zeros_initializer())
            # intersect重复batch_size次后进行拼接
            intersect = tf.compat.v1.tile(intersect[tf.newaxis, :], [tf.compat.v1.shape(first_ordr)[0], 1])  # [None, 1]
            first_ordr = tf.concat([first_ordr, intersect], axis=1)  # [None, sparse_x_len + 1] 截距项也加入一阶向量

        with tf.compat.v1.variable_scope('var/fm_second_order', reuse=tf.compat.v1.AUTO_REUSE):
            self.ordr2_emb_mat = tf.compat.v1.get_variable('embedding_matrix',
                                                           shape=[self.x_dim, self.emb_size],
                                                           dtype=tf.float32,
                                                           initializer=tf.initializers.random_normal(stddev=0.01))
            # 使用最大的index来作为空值
            # ordr2_emb_mat = tf.concat([self.ordr2_emb_mat, tf.zeros(shape=[1, self.emb_size])],
            #                           axis=0)  # [x_dim + 1, emb_size]
            dis_embs = tf.nn.embedding_lookup(self.ordr2_emb_mat, x)  # [None, sparse_x_len, emb_size]
            # sum -> sqr part
            sum_dis_embs = tf.reduce_sum(dis_embs, 1)  # [None, emb_size]
            sum_sqr_dis_embs = tf.square(sum_dis_embs)  # [None, emb_size]
            # sqr -> sum part
            sqr_dis_embs = tf.square(dis_embs)  # [None, sparse_x_len, emb_size]
            sqr_sum_dis_embs = tf.reduce_sum(sqr_dis_embs, 1)  # [None, emb_size]
            # second order
            second_ordr = 0.5 * (sum_sqr_dis_embs - sqr_sum_dis_embs)  # [None, emb_size]

        out_tensors = [first_ordr, second_ordr]  # shape = [None, sparse_x_len + 1 + emb_size]
        outputs = tf.concat(out_tensors, 1)
        z = self.build_mlp_network(outputs, self.layer_units, self.layer_activations, is_training)

        q0 = self.build_mlp_network(z, self.tower_units, self.tower_activations, is_training, disable_last_bn=True)
        q1 = self.build_mlp_network(z, self.tower_units, self.tower_activations, is_training, disable_last_bn=True)
        g = self.build_mlp_network(z, [1], ['sigmoid'], 'g_network')

        return q0, q1, g


    def tower_network(self, base_output, is_train):
        with tf.compat.v1.variable_scope('var/tower_networks', reuse=tf.compat.v1.AUTO_REUSE):
            towers = []
            for i in range(self.n_towers):
                if self.tower_units is None or self.tower_activations is None:
                    # 当不设定tower网络参数时, 直接将输入进来的tensor进行reduce_sum后输出(兼容fm)
                    print('no tower network')
                    print(base_output.shape)
                    print(tf.reduce_sum(base_output, axis=1, keepdims=True).shape)
                    towers.append(tf.reduce_sum(base_output, axis=1, keepdims=True))
                else:
                    # 若base_output为单一tensor, 则每个tower都直接使用这一tensor; 若为list, 则每个tower选取使用对应的tensor
                    tower_input = base_output if type(base_output) is not list else base_output[i]
                    tower_out = self.build_mlp_network(tower_input, self.tower_units, self.tower_activations, is_train, True)
                    towers.append(tower_out)
            return tf.concat(towers, 1, name='tower_outputs')



    def forward(self, is_train=True):
         return self.base_model(self.x, is_train)

        # return self.base_model(self.x, is_train)

    def drm(self, y_true, is_treat, y_pred, with_th=True):
        msk_1 = tf.cast(is_treat, tf.bool)
        msk_0 = tf.cast(1 - is_treat, tf.bool)
        y_true_1 = tf.boolean_mask(y_true, msk_1, axis=0)
        y_true_0 = tf.boolean_mask(y_true, msk_0, axis=0)
        y_pred_1 = tf.boolean_mask(y_pred, msk_1, axis=0)
        y_pred_0 = tf.boolean_mask(y_pred, msk_0, axis=0)

        if with_th:
            y_1_score = tf.nn.softmax(tf.nn.tanh(y_pred_1), axis=0)
            y_0_score = tf.nn.softmax(tf.nn.tanh(y_pred_0), axis=0)
        else:
            y_1_score = tf.nn.softmax(y_pred_1, axis=0)
            y_0_score = tf.nn.softmax(y_pred_0, axis=0)

        return -tf.reduce_sum(y_1_score * y_true_1) + tf.reduce_sum(y_0_score * y_true_0)

    def cal_loss(self):
        self.y_treatment, self.y_pic, self.y_hq = tf.reshape(self.y[:, 0], (-1, 1)), tf.reshape(self.y[:, 1], (-1, 1)), tf.reshape(self.y[:, 2], (-1, 1))
        self.t0_pic_pred , self.t0_hq_pred = tf.reshape(self.q0[:, 0], (-1, 1)), tf.reshape(self.q0[:, 1], (-1, 1))
        self.t1_pic_pred , self.t1_hq_pred = tf.reshape(self.q1[:, 0], (-1, 1)), tf.reshape(self.q1[:, 1], (-1, 1))

        if self.g_propensity:
            l00 = focal_loss(self.t0_pic_pred, self.y_pic) * (1 - self.y_treatment) / (1 + tf.exp(1 - self.g))
            l01 = focal_loss(self.t0_hq_pred, self.y_hq) * (1 - self.y_treatment) / (1 + tf.exp(1 - self.g))
            l10 = focal_loss(self.t1_pic_pred, self.y_pic) * self.y_treatment / (1 + tf.exp(self.g))
            l11 = focal_loss(self.t1_hq_pred, self.y_hq) * self.y_treatment / (1 + tf.exp(self.g))
        else:
            l00 = focal_loss(self.t0_pic_pred, self.y_pic) * (1 - self.y_treatment)
            l01 = focal_loss(self.t0_hq_pred, self.y_hq) * (1 - self.y_treatment)
            l10 = focal_loss(self.t1_pic_pred, self.y_pic) * self.y_treatment
            l11 = focal_loss(self.t1_hq_pred, self.y_hq) * self.y_treatment

        lg = focal_loss(self.g, self.y_treatment) * self.g_weight

        if self.use_sample_weight:
            w_treatment, w_pic, w_hq = tf.reshape(self.w[:, 0], (-1, 1)), tf.reshape(self.w[:, 1], (-1, 1)), tf.reshape(self.w[:, 2], (-1, 1))
        else:
            w_treatment, w_pic, w_hq = 1, 1, 1

        return tf.reduce_mean((l00 + l10) * w_pic * self.tower_weights[0]  + (l01 + l11) * w_hq * self.tower_weights[1] + lg)


    def print(self, msg):
        if self.logger is not None:
            self.logger.info(msg)
        else:
            print(msg)

    def build_model(self, x=None, y=None, w=None, mode=None):
        self.mode = mode

        with tf.compat.v1.variable_scope('input', reuse=tf.compat.v1.AUTO_REUSE):
            self.x = tf.reshape(x, shape=(-1, self.sparse_x_len))

            if y is not None:
                self.y = tf.cast(tf.reshape(y, (-1, 3)), dtype=tf.float32)

        with tf.compat.v1.variable_scope('train', reuse=tf.compat.v1.AUTO_REUSE):
            if mode == tf.estimator.ModeKeys.TRAIN:
               self.q0, self.q1, self.g = self.forward(is_train=True)
            else:
               self.q0, self.q1, self.g = self.forward(is_train=False)
            self.q0 = tf.reshape(self.q0, (-1, 2))
            self.q1 = tf.reshape(self.q1, (-1, 2))


            if mode == tf.estimator.ModeKeys.PREDICT:
                out_dict = {'prediction': tf.concat([self.q0, self.q1, self.g], axis=1)}

                export_outputs = {
                    tf.saved_model.DEFAULT_SERVING_SIGNATURE_DEF_KEY: tf.estimator.export.PredictOutput(out_dict)
                }

                return tf.estimator.EstimatorSpec(mode=mode,
                                                  predictions=out_dict,
                                                  export_outputs=export_outputs)


            self.w = w
            self.loss = self.cal_loss()
            pic_tr_auc, pic_tr_auc_op = tf.compat.v1.metrics.auc(self.y_pic, self.t1_pic_pred)
            pic_cr_auc, pic_cr_auc_op = tf.compat.v1.metrics.auc(self.y_pic, self.t0_pic_pred)

            hq_tr_auc, hq_tr_auc_op = tf.compat.v1.metrics.auc(self.y_hq, self.t1_hq_pred)
            hq_cr_auc, hq_cr_auc_op = tf.compat.v1.metrics.auc(self.y_hq, self.t0_hq_pred)

            tf.compat.v1.summary.scalar('loss', self.loss)
            tf.compat.v1.summary.scalar('pic_tr_auc', pic_tr_auc)
            tf.compat.v1.summary.scalar('pic_cr_auc', pic_cr_auc)

            tf.compat.v1.summary.scalar('hq_tr_auc', hq_tr_auc)
            tf.compat.v1.summary.scalar('hq_cr_auc', hq_cr_auc)

            eval_metric_ops = {
                'pic_tr_auc': (pic_tr_auc, pic_tr_auc_op),
                'pic_cr_auc': (pic_cr_auc, pic_cr_auc_op),
                'hq_tr_auc': (hq_tr_auc, hq_tr_auc_op),
                'hq_cr_auc': (hq_cr_auc, hq_cr_auc_op)
            }

            tensors_to_log = {'loss': self.loss,
                              'pic_tr_auc': pic_tr_auc_op,
                              'pic_cr_auc': pic_cr_auc_op,
                              'hq_tr_auc': hq_tr_auc_op,
                              'hq_cr_auc': hq_cr_auc_op}

            logging_hook = tf.estimator.LoggingTensorHook(tensors=tensors_to_log, every_n_iter=self.every_n_iter)
            hooks = [logging_hook, tf.estimator.StepCounterHook()]
                # 训练过程
            if mode == tf.estimator.ModeKeys.TRAIN:
                optimizer = tf.compat.v1.train.AdagradOptimizer(learning_rate=self.lr)
                grads, variables = zip(*optimizer.compute_gradients(self.loss))
                grads, global_norm = tf.clip_by_global_norm(grads, 5)
                self.train_op = optimizer.apply_gradients(zip(grads, variables),
                                                     global_step=tf.compat.v1.train.get_or_create_global_step())
                return tf.estimator.EstimatorSpec(mode=mode, loss=self.loss, train_op=self.train_op, training_hooks=hooks)


            elif mode == tf.estimator.ModeKeys.EVAL:
                return tf.estimator.EstimatorSpec(mode=mode, loss=self.loss, eval_metric_ops=eval_metric_ops, evaluation_hooks=hooks)

            else:
                raise ValueError('invalid mode: %s' % mode)


if __name__ == '__main__':
    tf.compat.v1.disable_eager_execution()

    layer_units = [128, 64]
    layer_activations = ['relu', 'relu']

    tower_units = [64, 32, 2]
    tower_activations = ['relu', 'relu', 'sigmoid']
    batch_size, x_dim, sparse_x_len, emb_size = 3, 100, 20, 5
    data_x = np.random.random_integers(0, x_dim - 1, size=(batch_size, sparse_x_len))

    data_y = [[1, 0, 0],
              [1, 1, 1],
              [0, 1, 0]]

    data_w = np.random.random_integers(1, 5, size=(batch_size, 3))

    placeholder_x = tf.compat.v1.placeholder(dtype=tf.int64, shape=(None, sparse_x_len))
    placeholder_y = tf.compat.v1.placeholder(dtype=tf.int64, shape=(None, 3))
    placeholder_w = tf.compat.v1.placeholder(dtype=tf.float32, shape=(None, 3))

    model = T_Learner(x_dim,
                      sparse_x_len,
                      emb_size,
                      layer_units=layer_units,
                      layer_activations=layer_activations,
                      tower_units=tower_units,
                      tower_activations=tower_activations,
                      n_towers=2,
                      tower_weights='0.8,0.2',
                      fl_gamma=0.0,
                      fl_alpha=1.0,
                      alpha=0.5,
                      beta=0.2,
                      drm_coef=10,
                      base_coef=0.1,
                      lr=0.001,
                      logger=None,
                      bn_decay=0.9,
                      enable_drm=False,
                      use_sample_weight=True,
                      batch_norm=True,
                      g_weight=0.1)

    model.build_model(x=placeholder_x, y=placeholder_y, w=placeholder_w, mode=tf.estimator.ModeKeys.TRAIN)

    with tf.compat.v1.Session() as sess:
        sess.run(tf.compat.v1.global_variables_initializer())
        sess.run(tf.compat.v1.local_variables_initializer())
        for _ in range(100):
            _, loss, l0, l1, h0, h1 = sess.run([model.train_op, model.loss, model.t0_pic_pred, model.t1_pic_pred, model.t0_hq_pred, model.t1_hq_pred],
                                       feed_dict={model.x: data_x,
                                                  model.y: data_y,
                                                  model.w: data_w
                                                  })
            print(loss)
        print(l0)
        print(l1)





